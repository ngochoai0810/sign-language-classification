"""Handwritten training and validation with resumable experiment artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from asl.config import Config, dump_config, set_seed, setup_logging
from asl.data.dataset import build_dataloaders
from asl.engine.checkpoint import (is_improvement, load_checkpoint, save_checkpoint,
                                   weights_payload, write_checkpoint)
from asl.engine.early_stopping import EarlyStopping
from asl.models.registry import build_model, count_parameters, summarize

LOG = logging.getLogger(__name__)
HISTORY_FIELDS = ('epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr', 'epoch_time_s')


class _TrainingSubset(Subset):
    """Expose the original transform to the existing data worker initializer."""

    @property
    def transform(self):
        return self.dataset.transform


def build_training_dataloaders(cfg: Config) -> dict[str, DataLoader]:
    """Apply optional smoke-run limits without changing the data pipeline."""
    loaders = build_dataloaders(cfg)
    for name, loader in loaders.items():
        limit = cfg.training.get(f'max_{name}_samples')
        if limit is None:
            continue
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError(f'training.max_{name}_samples must be a positive integer')
        indices = torch.randperm(
            len(loader.dataset), generator=torch.Generator().manual_seed(cfg.project.seed),
        ).tolist()[:limit]
        loaders[name] = DataLoader(
            _TrainingSubset(loader.dataset, indices),
            batch_size=loader.batch_size, shuffle=name == 'train',
            num_workers=loader.num_workers, pin_memory=loader.pin_memory,
            drop_last=loader.drop_last, worker_init_fn=loader.worker_init_fn,
            generator=loader.generator,
        )
    return loaders


def build_optimizer(model: nn.Module, cfg: Config):
    parameters = [p for p in model.parameters() if p.requires_grad]
    options = dict(lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    name = cfg.training.optimizer.lower()
    if name == 'adam':
        return torch.optim.Adam(parameters, **options)
    if name == 'sgd':
        return torch.optim.SGD(parameters, momentum=cfg.training.momentum, **options)
    raise ValueError(f'Unknown optimizer: {name}')


def build_scheduler(optimizer, cfg: Config):
    settings = cfg.training.scheduler
    if settings.name in (None, 'none'):
        return None
    if settings.name != 'reduce_on_plateau' or settings.monitor != 'val_loss':
        raise ValueError('Supported scheduler: reduce_on_plateau on val_loss, or none')
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=settings.mode, factor=settings.factor, patience=settings.patience,
    )


def make_run_id(cfg: Config) -> str:
    initialization = 'pretrained' if cfg.model.pretrained else 'scratch'
    return f'{cfg.model.name}_{initialization}_{datetime.now():%Y%m%d-%H%M%S-%f}'


def _epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    device = torch.device(device)
    if training:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()
    total_loss, correct, count = 0.0, 0, 0
    amp = device.type == 'cuda' and scaler is not None and scaler.is_enabled()
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; check images and learning rate')
            if training:
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            count += len(labels)
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            total_loss += loss.detach().item() * len(labels)
    if not count:
        raise ValueError('DataLoader contains no samples')
    return {'loss': total_loss / count, 'acc': correct / count}


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion,
                    optimizer, device: str, scaler=None) -> dict[str, float]:
    return _epoch(model, loader, criterion, device, optimizer, scaler)


def validate(model: nn.Module, loader: DataLoader, criterion,
             device: str) -> dict[str, float]:
    return _epoch(model, loader, criterion, device)


def _validate_resume(cfg, previous):
    for key in ('model', 'data', 'project'):
        current_value, old_value = cfg.to_dict()[key], previous[key]
        if key == 'data':
            current_value = {k: v for k, v in current_value.items() if k != 'sources'}
            old_value = {k: v for k, v in old_value.items() if k != 'sources'}
        if current_value != old_value:
            raise ValueError(f'Resume config differs in {key}')
    if previous.get('manifest_sha256') != cfg.manifest_sha256:
        raise ValueError('Resume manifest differs from original run')
    for key in set(cfg.training.to_dict()) | set(previous['training']):
        if key not in {'epochs', 'num_workers', 'cpu_threads'} and (
            cfg.training.get(key) != previous['training'].get(key)
        ):
            current = cfg.training.get(key)
            if isinstance(current, Config):
                current = current.to_dict()
            if current != previous['training'].get(key):
                raise ValueError(f'Resume training config differs in {key}')


def fit(cfg: Config, resume: Path | None = None) -> Path:
    """Train, giữ checkpoint tốt nhất và lưu trạng thái theo lịch của config."""
    if cfg.training.epochs < 1 or cfg.training.batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    interval = cfg.training.checkpoint.get('every_n_epochs', 0)
    if type(interval) is not int or interval < 0:
        raise ValueError('training.checkpoint.every_n_epochs must be a nonnegative integer')
    set_seed(cfg.project.seed)
    if cfg.training.get('cpu_threads') is not None:
        torch.set_num_threads(int(cfg.training.cpu_threads))
    manifest = Path(cfg.paths.interim) / 'split_manifest.csv'
    cfg.raw['manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = load_checkpoint(resume) if resume is not None else None
    portable_resume = checkpoint is not None and 'history_rows' in checkpoint
    if checkpoint:
        _validate_resume(cfg, checkpoint['cfg'])
    in_place = resume is not None and not portable_resume
    run = (Path(resume).resolve().parent if in_place else
           Path(cfg.paths.outputs) / 'runs' / make_run_id(cfg))
    run.mkdir(parents=True, exist_ok=in_place)
    setup_logging(run / 'train.log')
    LOG.info('Device=%s | manifest SHA256=%s', device, cfg.manifest_sha256)
    loaders = build_training_dataloaders(cfg)
    LOG.info('Samples: %s', {k: len(v.dataset) for k, v in loaders.items()})
    model = build_model(cfg, load_weights=checkpoint is None).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda' and cfg.training.amp)
    stopping = cfg.training.early_stopping
    early = EarlyStopping(stopping.patience, cfg.training.checkpoint.mode, stopping.min_delta)
    criterion = nn.CrossEntropyLoss()
    monitor = cfg.training.checkpoint.monitor
    if monitor not in {'val_accuracy', 'val_loss'}:
        raise ValueError(f'Unknown checkpoint monitor: {monitor}')
    mode = cfg.training.checkpoint.mode
    best = -math.inf if mode == 'max' else math.inf
    best_val_acc, start = -math.inf, 1
    classes = sorted(cfg.data.classes)
    history = run / 'history.csv'
    rows = []
    hardware = checkpoint.get('training_hardware', []) if checkpoint else []
    device_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'
    if device_name not in hardware:
        hardware.append(device_name)
    if checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state'])
        scaler.load_state_dict(checkpoint['scaler_state'])
        best, best_val_acc = checkpoint['best_metric'], checkpoint['best_val_acc']
        early.best, early._counter = checkpoint['early_best'], checkpoint['early_counter']
        start = checkpoint['epoch'] + 1
        if portable_resume:
            # Run mới cho phép quay lại một mốc cũ và giữ nguyên run ban đầu.
            rows = checkpoint['history_rows']
            best_checkpoint = checkpoint['best_checkpoint']
            if best_checkpoint is None:
                best_checkpoint = weights_payload(checkpoint)
            write_checkpoint(run / 'best.pth', best_checkpoint)
            for epoch in range(interval, start, interval):
                name = f'epoch_{epoch:02d}.pth'
                previous = Path(resume).parent / name
                if previous.is_file():
                    shutil.copyfile(previous, run / name)
            current_name = f'epoch_{checkpoint["epoch"]:02d}.pth'
            if not (run / current_name).exists():
                shutil.copyfile(resume, run / current_name)
        else:
            if not history.is_file():
                raise FileNotFoundError('Resume requires history.csv next to the checkpoint')
            with history.open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
        if not rows or int(rows[-1]['epoch']) != start - 1:
            raise ValueError('history.csv does not end at checkpoint epoch; use last.pth')
        torch.set_rng_state(checkpoint['torch_rng'])
        random.setstate(checkpoint['python_rng'])
        if device == 'cuda' and checkpoint.get('cuda_rng'):
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        for name, state in checkpoint['loader_rng'].items():
            loaders[name].generator.set_state(state)
    if not in_place:
        (run / 'class_names.json').write_text(json.dumps(classes), encoding='utf-8')
        (run / 'model_summary.txt').write_text(summarize(model, cfg.data.img_size), encoding='utf-8')
        with history.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    dump_config(cfg, run / 'config.yaml')
    (run / 'training_hardware.json').write_text(json.dumps(hardware), encoding='utf-8')
    LOG.info('Parameters (total, trainable): %s', count_parameters(model))
    for epoch in range(start, cfg.training.epochs + 1):
        dataset = loaders['train'].dataset
        while hasattr(dataset, 'dataset'):
            dataset = dataset.dataset
        dataset.transform.set_random_seed(cfg.project.seed + epoch)
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]['lr']
        train = train_one_epoch(model, loaders['train'], criterion, optimizer, device, scaler)
        val = validate(model, loaders['val'], criterion, device)
        if scheduler is not None:
            scheduler.step(val['loss'])
        metric = val['acc'] if monitor == 'val_accuracy' else val['loss']
        improved = is_improvement(metric, best, mode)
        if improved:
            best = metric
        best_val_acc = max(best_val_acc, val['acc'])
        should_stop = early.step(metric) if stopping.enabled else False
        row = dict(epoch=epoch, train_loss=train['loss'], train_acc=train['acc'],
                   val_loss=val['loss'], val_acc=val['acc'], lr=learning_rate,
                   epoch_time_s=time.perf_counter() - started)
        with history.open('a', encoding='utf-8', newline='') as handle:
            csv.DictWriter(handle, fieldnames=HISTORY_FIELDS).writerow(row)
        rows.append(row)
        state = dict(best_metric=best, best_val_acc=best_val_acc,
                     scheduler_state=scheduler.state_dict() if scheduler else None,
                     scaler_state=scaler.state_dict(), early_best=early.best,
                     early_counter=early.counter, torch_rng=torch.get_rng_state(),
                     python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else [],
                     loader_rng={name: loader.generator.get_state() for name, loader in loaders.items()},
                     training_hardware=hardware)
        if improved:
            if interval:
                # best.pth chỉ cần trọng số và metadata để dựng model khi demo.
                save_checkpoint(run / 'best.pth', model, None, epoch, val['acc'], cfg, classes)
            else:
                save_checkpoint(run / 'best.pth', model, optimizer, epoch, val['acc'], cfg, classes, **state)
        if interval and epoch % interval == 0:
            # Giữ cả best tại thời điểm lưu để checkpoint tự đủ thông tin restore.
            best_checkpoint = None if improved else load_checkpoint(run / 'best.pth')
            save_checkpoint(run / f'epoch_{epoch:02d}.pth', model, optimizer, epoch,
                            val['acc'], cfg, classes, history_rows=rows,
                            best_checkpoint=best_checkpoint, **state)
        elif not interval:
            save_checkpoint(run / 'last.pth', model, optimizer, epoch, val['acc'], cfg, classes, **state)
        LOG.info('Epoch %d/%d: train loss=%.4f acc=%.4f | val loss=%.4f acc=%.4f | %.1fs%s',
                 epoch, cfg.training.epochs, train['loss'], train['acc'], val['loss'],
                 val['acc'], row['epoch_time_s'], ' | saved best' if improved else '')
        if stopping.enabled:
            LOG.info('Epochs without improvement: %d', early.counter)
        if should_stop and stopping.stop:
            LOG.info('Early stopping')
            break
    return run
