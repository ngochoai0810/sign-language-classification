"""Loại ảnh lỗi, ảnh quá nhỏ, ảnh trùng; cảnh báo class lệch.

Spec: docs/specs/01-data-pipeline.md mục 5
"""

from __future__ import annotations

from pathlib import Path

from asl.config import Config


def phash(image_path: Path) -> int:
    """Perceptual hash 64-bit của một ảnh."""
    raise NotImplementedError


def hamming(a: int, b: int) -> int:
    """Hamming distance giữa hai hash."""
    raise NotImplementedError


def find_duplicates(paths: list[Path], threshold: int) -> list[Path]:
    """Trả về danh sách ảnh TRÙNG cần bỏ, giữ lại ảnh đầu của mỗi nhóm.

    Chỉ dedup TRONG CÙNG MỘT CLASS. Hai ký hiệu khác nhau có thể có phash gần
    nhau nếu nền giống nhau, và bỏ oan sẽ làm lệch dữ liệu.
    """
    raise NotImplementedError


def clean(cfg: Config, root: Path) -> Path:
    """Làm sạch toàn bộ root, ghi data/interim/clean_report.csv.

    Bỏ: ảnh không decode được, ảnh có min(h, w) < cfg.data.clean.min_side,
    ảnh trùng. Convert grayscale sang 3 channel RGB (không bỏ).
    Cảnh báo (không bỏ) nếu class lệch hơn imbalance_warn_factor lần median.

    Returns:
        Đường dẫn clean_report.csv.
    """
    raise NotImplementedError
