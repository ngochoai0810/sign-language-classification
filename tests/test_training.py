"""Training behavior, checkpoint round trips and early stopping."""
import csv
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from asl.config import load_config
from asl.engine.checkpoint import is_improvement, load_checkpoint, save_checkpoint
from asl.engine.early_stopping import EarlyStopping
from asl.engine.trainer import train_one_epoch, validate


def test_train_updates_and_validation_preserves_parameters_and_bn():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    loader = DataLoader(TensorDataset(torch.randn(7, 4), torch.arange(7) % 2), batch_size=4)
    before = model[0].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trained = train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, 'cpu')
    assert not torch.equal(before, model[0].weight)
    assert math.isfinite(trained['loss']) and 0 <= trained['acc'] <= 1
    state = {key: value.clone() for key, value in model.state_dict().items()}
    measured = validate(model, loader, nn.CrossEntropyLoss(), 'cpu')
    assert not model.training
    assert all(torch.equal(state[key], value) for key, value in model.state_dict().items())
    with torch.no_grad():
        logits = model(loader.dataset.tensors[0])
        expected_loss = nn.CrossEntropyLoss()(logits, loader.dataset.tensors[1]).item()
    assert measured['loss'] == pytest.approx(expected_loss)


def test_checkpoint_roundtrip(tmp_path):
    cfg = load_config('configs/base.yaml')
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / 'best.pth'
    save_checkpoint(path, model, optimizer, 1, 0.5, cfg, sorted(cfg.data.classes),
                    scheduler_state=None, best_val_acc=0.5)
    result = load_checkpoint(path)
    rebuilt = nn.Linear(4, 2)
    rebuilt.load_state_dict(result['state_dict'])
    for expected, actual in zip(model.parameters(), rebuilt.parameters()):
        torch.testing.assert_close(expected, actual)
    assert result['img_size'] == cfg.data.img_size
    assert result['class_names'] == sorted(cfg.data.classes)
    assert not path.with_suffix('.pth.tmp').exists()


def test_early_stopping_and_nonfinite():
    early = EarlyStopping(patience=2, mode='max', min_delta=0.01)
    assert not early.step(0.5)
    assert not early.step(0.505)
    assert early.step(0.50)
    assert not early.step(0.6)
    assert early.counter == 0
    assert not is_improvement(float('nan'), 0.5, 'max')
    assert is_improvement(0.2, 0.3, 'min')
    with pytest.raises(ValueError):
        is_improvement(0.1, 0.2, 'invalid')


def test_fit_resume_matches_uninterrupted_and_rejects_changed_manifest(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from asl.engine import trainer

    torch.set_num_threads(2)
    interim = tmp_path / 'interim'
    interim.mkdir()
    manifest = interim / 'split_manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['path', 'class', 'split'])
        writer.writeheader()
        for split in ['train', 'val', 'test']:
            for index in range(4):
                name = f'{split}_{index}.png'
                pixels = np.random.default_rng(index).integers(0, 256, (36, 36, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(interim / name)
                writer.writerow(dict(path=name, **{'class': ['A', 'B'][index % 2]}, split=split))

    def tiny_model(*args, **kwargs):
        return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))

    monkeypatch.setattr(trainer, 'build_model', tiny_model)
    monkeypatch.setattr(trainer, 'summarize', lambda *args: 'tiny model')
    overrides = {'paths.interim': interim.as_posix(), 'paths.outputs': tmp_path.as_posix(),
                 'data.classes': ['A', 'B'], 'data.img_size': 32,
                 'training.num_workers': 0, 'training.batch_size': 3, 'training.epochs': 1,
                 'training.max_train_samples': 3, 'training.max_val_samples': 2,
                 'training.checkpoint.every_n_epochs': 0,
                 'data.augment.online_enabled': True, 'data.pre_resize_size': 36}
    cfg = load_config('configs/base.yaml', overrides)
    original_loaders = trainer.build_dataloaders(cfg)
    limited_loaders = trainer.build_training_dataloaders(cfg)
    assert {name: len(loader.dataset) for name, loader in original_loaders.items()} == {
        'train': 4, 'val': 4, 'test': 4,
    }
    assert {name: len(loader.dataset) for name, loader in limited_loaders.items()} == {
        'train': 3, 'val': 2, 'test': 4,
    }
    subset = limited_loaders['train'].dataset
    assert subset.transform is subset.dataset.transform
    run = trainer.fit(load_config('configs/base.yaml', overrides))
    for name in ['best.pth', 'last.pth', 'history.csv', 'config.yaml', 'class_names.json',
                 'model_summary.txt', 'train.log']:
        assert (run / name).is_file()
    overrides['training.epochs'] = 2
    assert trainer.fit(load_config('configs/base.yaml', overrides), run / 'last.pth') == run
    resumed = load_checkpoint(run / 'last.pth')
    full_run = trainer.fit(load_config('configs/base.yaml', overrides))
    full = load_checkpoint(full_run / 'last.pth')
    for key in full['state_dict']:
        torch.testing.assert_close(resumed['state_dict'][key], full['state_dict'][key], rtol=0, atol=0)
    assert resumed['scheduler_state'] == full['scheduler_state']
    assert resumed['epoch'] == 2
    with (run / 'history.csv').open() as handle:
        assert [row['epoch'] for row in csv.DictReader(handle)] == ['1', '2']
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(ValueError, match='manifest'):
        trainer.fit(load_config('configs/base.yaml', overrides), run / 'last.pth')


def test_resume_periodic_checkpoint_without_original_run(tmp_path, monkeypatch):
    from PIL import Image
    from asl.engine import trainer

    manifest = tmp_path / 'split_manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['path', 'class', 'split'])
        for split in ('train', 'val', 'test'):
            for label in ('A', 'B'):
                path = tmp_path / f'{split}_{label}.png'
                Image.new('RGB', (32, 32), 'red' if label == 'A' else 'blue').save(path)
                writer.writerow([path.name, label, split])

    monkeypatch.setattr(trainer, 'build_model', lambda *a, **k: nn.Sequential(
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)))
    monkeypatch.setattr(trainer, 'summarize', lambda *args: 'test model')
    overrides = {'paths.interim': tmp_path.as_posix(), 'paths.outputs': tmp_path.as_posix(),
                 'data.classes': ['A', 'B'], 'data.img_size': 32, 'data.pre_resize_size': 32,
                 'training.cpu_threads': 2, 'training.num_workers': 0, 'training.epochs': 4}
    cfg = load_config('configs/scratch_comparison.yaml', overrides)
    full_run = trainer.fit(cfg)
    copied = tmp_path / 'standalone.pth'
    copied.write_bytes((full_run / 'epoch_02.pth').read_bytes())
    resumed_run = trainer.fit(load_config('configs/scratch_comparison.yaml', overrides), copied)
    full = load_checkpoint(full_run / 'epoch_04.pth')
    resumed = load_checkpoint(resumed_run / 'epoch_04.pth')
    for key in full['state_dict']:
        torch.testing.assert_close(full['state_dict'][key], resumed['state_dict'][key], rtol=0, atol=0)
    assert load_checkpoint(resumed_run / 'best.pth')['epoch'] == load_checkpoint(full_run / 'best.pth')['epoch']
    assert 'optimizer_state' not in load_checkpoint(resumed_run / 'best.pth')
    assert (resumed_run / 'epoch_02.pth').is_file()
    assert [row['epoch'] for row in resumed['history_rows']] == [1, 2, 3, 4]
