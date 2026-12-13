"""Transforms RGB dùng khi nạp ảnh train, validation, test và inference."""

from __future__ import annotations

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

from asl.config import Config


def _letterbox(size: int) -> list[A.BasicTransform]:
    return [
        A.LongestMaxSize(max_size=size, interpolation=cv2.INTER_AREA, p=1),
        A.PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT, p=1),
    ]


def _to_model_input(cfg: Config) -> list[A.BasicTransform]:
    stats = cfg.data.normalize
    return [A.Normalize(mean=stats.mean, std=stats.std), ToTensorV2()]


def build_train_tf(cfg: Config) -> A.Compose:
    """Tăng cường ảnh lúc nạp train, trả về tensor CHW ở cỡ đầu vào của model."""
    size = cfg.data.img_size
    canvas = max(size, cfg.data.get("pre_resize_size", size))
    augment = cfg.data.augment
    rotate = augment.rotate
    affine = augment.shift_scale_rotate
    brightness = augment.brightness_contrast
    transforms = [
        *_letterbox(canvas),
        A.Rotate(limit=rotate.limit, border_mode=cv2.BORDER_CONSTANT, p=rotate.p),
        A.Affine(
            translate_percent=(-affine.shift_limit, affine.shift_limit),
            scale=(1 - affine.scale_limit, 1 + affine.scale_limit),
            rotate=affine.rotate_limit,
            keep_ratio=True,
            border_mode=cv2.BORDER_CONSTANT,
            p=affine.p,
        ),
        A.RandomCrop(height=size, width=size, p=1),
        A.RandomBrightnessContrast(
            brightness_limit=brightness.brightness_limit,
            contrast_limit=brightness.contrast_limit,
            p=brightness.p,
        ),
    ]

    flip = augment.get("horizontal_flip")
    if flip is not None and flip.p > 0:
        transforms.append(A.HorizontalFlip(p=flip.p))
    hue = augment.get("hue_saturation")
    if hue is not None and hue.p > 0:
        transforms.append(A.HueSaturationValue(**hue.to_dict()))

    return A.Compose([*transforms, *_to_model_input(cfg)], seed=cfg.project.seed)


def build_eval_tf(cfg: Config) -> A.Compose:
    """Giữ toàn bộ khung hình và dùng cùng transform cho val, test, inference."""
    return A.Compose([*_letterbox(cfg.data.img_size), *_to_model_input(cfg)])
