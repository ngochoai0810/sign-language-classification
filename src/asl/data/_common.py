"""Tiện ích dùng chung của pipeline dữ liệu: duyệt ảnh, hardlink, bảng tra.

Tách riêng để sources, merge và clean đều import được mà không tạo vòng:
sources cần hàm chọn ảnh đa dạng của clean, còn clean cần bảng tra mà merge
ghi ra.

Spec: docs/specs/01-data-pipeline.md
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
from pathlib import Path

LOG = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

#: Tên file bảng tra đặt trong mỗi cây ảnh.
INDEX_NAME = "_index.csv"

#: Cột của bảng tra. `source` rỗng ở tầng ingest, merge mới điền.
FIELDS = ["path", "src_path", "class", "source", "member"]


def iter_images(folder: Path):
    """Duyệt file ảnh trong một thư mục, theo thứ tự tên để tái lập được."""
    if not Path(folder).is_dir():
        return
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        if entry.is_file() and Path(entry.name).suffix.lower() in IMAGE_EXTS:
            yield Path(entry.path)


def class_dirs(root: Path) -> dict[str, Path]:
    """Thư mục con của root, khoá là tên class đã viết hoa."""
    root = Path(root)
    if not root.is_dir():
        return {}
    return {
        entry.name.upper(): Path(entry.path)
        for entry in sorted(os.scandir(root), key=lambda e: e.name)
        if entry.is_dir()
    }


def link_or_copy(src: Path, dst: Path) -> bool:
    """Hardlink nếu được, nếu không thì copy. Trả về True nếu đã hardlink.

    Hardlink trên cùng một ổ NTFS là tức thì và không tốn thêm dung lượng, nên
    ingest hàng chục nghìn ảnh mất vài giây thay vì vài phút. Nó KHÔNG sửa gì
    trong raw/: chỉ thêm một tên trỏ vào cùng dữ liệu, xoá bản interim không
    ảnh hưởng bản gốc. An toàn vì pipeline không bao giờ sửa ảnh tại chỗ —
    bước split ghi ảnh đã resize ra file MỚI trong processed/.
    """
    dst = Path(dst)
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return True
    except OSError:
        shutil.copy2(src, dst)
        return False


def write_index(path: Path, rows: list[dict[str, str]]) -> None:
    """Ghi bảng tra ảnh -> (class, nguồn, người chụp)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def read_index(root: Path) -> list[dict[str, str]]:
    """Đọc bảng tra của một cây ảnh."""
    path = Path(root) / INDEX_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"không tìm thấy {path}\n"
            f"  chạy trước: python scripts/01_prepare_data.py --config configs/base.yaml"
        )
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
