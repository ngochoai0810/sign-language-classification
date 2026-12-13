"""Kiểm kích thước, độ tái lập và các phép augment dành cho train."""

from pathlib import Path

import albumentations as A
import numpy as np
import pytest
import torch

from asl.config import ConfigError, load_config
from asl.data.transforms import build_eval_tf, build_train_tf

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


@pytest.fixture
def cfg():
    return load_config(CONFIG)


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
