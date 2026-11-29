"""Bảng so sánh hai mô hình, và kiểm điều kiện so sánh công bằng.

Spec: docs/specs/04-evaluation.md mục 6, docs/specs/03-training.md mục 7
"""

from __future__ import annotations

from pathlib import Path


class UnfairComparisonError(Exception):
    """Hai run không đủ điều kiện để đem so sánh với nhau."""


def check_fair_comparison(run_dirs: list[Path]) -> None:
    """Kiểm checklist ở docs/specs/03-training.md mục 7 TRƯỚC KHI in bảng.

    Mọi dòng phải giống nhau giữa các run:
        split_manifest_sha256, project.seed, training.epochs,
        training.batch_size, data.img_size, data.augment (toàn khối),
        data.classes

    Được phép khác: training.lr và model.pretrained - đó chính là biến ta đang
    so sánh.

    Raises:
        UnfairComparisonError: Nêu rõ key nào lệch và giá trị mỗi bên là gì.

    Bảng so sánh của hai run khác dữ liệu là bảng vô nghĩa, và đây đúng là loại
    lỗi mà một bảng đẹp sẽ che mất.
    """
    raise NotImplementedError


def build_comparison(run_dirs: list[Path]) -> list[dict]:
    """Đọc metrics.json của mỗi run, trả về các hàng của bảng so sánh.

    Chỉ ĐỌC metrics.json, không tự tính lại số nào.

    Năm hàng theo đúng format đề bài:
        Test accuracy (%)
        F1-score trung bình (macro)
        Số tham số
        Epoch tốt nhất
        Thời gian train

    Ba hàng thêm, vì chúng nói được nhiều hơn:
        Accuracy trên ảnh tự chụp (%)
        Epoch đầu tiên đạt val_acc >= 80%
        Generalization gap (train_acc - val_acc ở best epoch)
    """
    raise NotImplementedError


def write_comparison(rows: list[dict], md_path: Path,
                     csv_path: Path) -> tuple[Path, Path]:
    """Ghi outputs/comparison.md (dán thẳng vào báo cáo) và comparison.csv."""
    raise NotImplementedError
