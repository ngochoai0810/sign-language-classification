"""Kiểm kích thước, độ tái lập và các phép augment dành cho train."""

import csv
from pathlib import Path

import albumentations as A
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from asl.config import ConfigError, load_config
from asl.data.dataset import build_dataloaders
from asl.data.transforms import build_eval_tf, build_train_tf, compute_train_stats

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


@pytest.fixture
def cfg():
    return load_config(CONFIG, {"data.img_size": 128, "data.pre_resize_size": 144,
                                "data.augment.online_enabled": True})


@pytest.fixture
def dummy_image():
    return np.random.default_rng(123).integers(0, 256, (144, 144, 3), dtype=np.uint8)


def test_eval_tf_is_deterministic(cfg, dummy_image):
    tf = build_eval_tf(cfg)
    assert torch.equal(tf(image=dummy_image)["image"], tf(image=dummy_image)["image"])


def test_train_tf_is_random_and_seeded(cfg, dummy_image):
    tf = build_train_tf(cfg)
    first = tf(image=dummy_image)["image"]
    assert torch.equal(first, build_train_tf(cfg)(image=dummy_image)["image"])
    assert any(not torch.equal(first, tf(image=dummy_image)["image"]) for _ in range(4))


@pytest.mark.parametrize("shape", [(144, 144), (80, 160)])
def test_both_output_correct_shape(cfg, shape):
    image = np.zeros((*shape, 3), dtype=np.uint8)
    assert cfg.data.img_size == 128
    for build in (build_train_tf, build_eval_tf):
        result = build(cfg)(image=image)["image"]
        assert result.shape == (3, 128, 128)
        assert result.dtype == torch.float32


def test_eval_keeps_image_edges(cfg):
    image = np.zeros((144, 144, 3), dtype=np.uint8)
    image[:, :4, 0] = 255
    image[:, -4:, 2] = 255
    result = build_eval_tf(cfg)(image=image)["image"]
    assert result[0, 64, 0] > 0
    assert result[2, 64, -1] > 0


def test_train_has_requested_augmentations_without_flips(cfg):
    ops = build_train_tf(cfg).transforms
    assert next(op for op in ops if isinstance(op, A.Rotate)).limit == (-15, 15)
    assert any(isinstance(op, A.Affine) for op in ops)
    assert any(isinstance(op, A.RandomBrightnessContrast) for op in ops)
    crop = next(op for op in ops if isinstance(op, A.RandomCrop))
    assert (crop.height, crop.width) == (128, 128)
    assert not any(isinstance(op, (A.HorizontalFlip, A.VerticalFlip)) for op in ops)


def test_config_rejects_vertical_flip():
    with pytest.raises(ConfigError, match="data.augment.vertical_flip"):
        load_config(CONFIG, {"data.augment.vertical_flip": {"p": 1}})


def test_train_stats_uses_only_train_pixels(tmp_path):
    manifest = tmp_path / "split_manifest.csv"
    first = np.array([[[0, 17, 61]]], dtype=np.uint8)
    second = np.array([[[255, 83, 109], [177, 211, 201]]], dtype=np.uint8)
    Image.fromarray(first).save(tmp_path / "one.png")
    Image.fromarray(second).save(tmp_path / "two.png")
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([
            ("path", "split", "class"),
            ("one.png", "train", "A"),
            ("two.png", "train", "B"),
            ("unavailable-val.png", "val", "A"),
            ("unavailable-test.png", "test", "B"),
        ])

    counts, mean, std = compute_train_stats(manifest)
    pixels = np.concatenate((first.reshape(-1, 3), second.reshape(-1, 3))) / 255
    assert counts == {"A": 1, "B": 1}
    np.testing.assert_allclose(mean, pixels.mean(axis=0))
    np.testing.assert_allclose(std, pixels.std(axis=0))


def test_eval_uses_configured_rgb_normalization(cfg):
    color = np.array([16, 150, 232], dtype=np.uint8)
    image = np.broadcast_to(color, (144, 144, 3)).copy()
    expected = (color / 255 - np.array(cfg.data.normalize.mean)) / np.array(cfg.data.normalize.std)
    output = build_eval_tf(cfg)(image=image)["image"]
    np.testing.assert_allclose(output[:, 64, 64].numpy(), expected, atol=1e-6)


def test_dataloaders_read_each_split_and_preserve_eval_order(tmp_path, cfg):
    interim = tmp_path / "interim"
    images = tmp_path / "ảnh ký hiệu"
    interim.mkdir()
    images.mkdir()
    color = np.array([16, 150, 232], dtype=np.uint8)
    samples = {"train": "AZK", "val": "ZA", "test": "K"}
    with (interim / "split_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "split", "class", "source", "member"))
        for split, labels in samples.items():
            for label in labels:
                name = f"{split}_{label}.png"
                Image.new("RGB", (144, 144), tuple(int(value) for value in color)).save(images / name)
                writer.writerow((f"../{images.name}/{name}", split, label, "asl_hg", "P1"))

    loader_cfg = load_config(CONFIG, {
        "paths.interim": str(interim),
        "data.img_size": 128,
        "data.pre_resize_size": 144,
        "data.augment.online_enabled": True,
        "data.classes": cfg.data.classes[::-1],
        "training.batch_size": 2,
        "training.num_workers": 0,
    })
    loaders = build_dataloaders(loader_cfg)
    assert {split: len(loader.dataset) for split, loader in loaders.items()} == {
        "train": 3, "val": 2, "test": 1,
    }
    assert isinstance(loaders["train"].sampler, RandomSampler)
    train_batches = list(loaders["train"])
    assert [len(labels) for _, labels in train_batches] == [2, 1]
    assert sorted(torch.cat([labels for _, labels in train_batches]).tolist()) == [0, 10, 25]
    for images_batch, labels in train_batches:
        assert images_batch.shape == (len(labels), 3, 128, 128)
        assert images_batch.dtype == torch.float32
        assert labels.dtype == torch.long

    expected_rgb = (color / 255 - np.array(loader_cfg.data.normalize.mean)) / np.array(loader_cfg.data.normalize.std)
    for split, expected_labels in (("val", [25, 0]), ("test", [10])):
        loader = loaders[split]
        assert isinstance(loader.sampler, SequentialSampler)
        images_batch, labels = next(iter(loader))
        assert labels.tolist() == expected_labels
        assert loader.dataset.sources == ["asl_hg"] * len(expected_labels)
        assert loader.dataset.members == ["P1"] * len(expected_labels)
        np.testing.assert_allclose(images_batch[0, :, 64, 64].numpy(), expected_rgb, atol=1e-6)
        assert torch.equal(images_batch, next(iter(loader))[0])
