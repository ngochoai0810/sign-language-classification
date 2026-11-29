"""Gộp mọi nguồn vào data/interim/merged/<class>/, giữ prefix nguồn.

Spec: docs/specs/01-data-pipeline.md mục 6
"""

from __future__ import annotations

from pathlib import Path

from asl.config import Config


def merge(cfg: Config) -> Path:
    """Copy (hoặc hardlink) mọi ảnh đã ingest vào một cây class duy nhất.

    Sau khi gộp, in ra stdout bảng số ảnh mỗi class TÁCH THEO NGUỒN - nhóm cần
    thấy ngay nếu một nguồn bị thiếu hẳn một class nào.

    Returns:
        Đường dẫn data/interim/merged.
    """
    raise NotImplementedError


def count_by_class_and_source(root: Path) -> dict[tuple[str, str], int]:
    """Đếm ảnh theo (class, source), source suy ra từ prefix tên file."""
    raise NotImplementedError
