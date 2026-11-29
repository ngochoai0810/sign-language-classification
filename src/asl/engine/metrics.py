"""Accuracy, macro F1, classification report, và accuracy tách theo nguồn.

Spec: docs/specs/03-training.md, docs/specs/04-evaluation.md mục 3 và 4
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Trung bình KHÔNG trọng số qua 26 class - mọi class quan trọng như nhau.

    Chọn macro thay vì weighted vì các class ở đây cân bằng và ta không muốn
    một class nhiều ảnh che lấp class ít ảnh.
    """
    raise NotImplementedError


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: list[str]) -> str:
    """sklearn classification_report với digits=4, ghi nguyên văn ra file."""
    raise NotImplementedError


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray,
                 class_names: list[str]) -> dict[str, float]:
    raise NotImplementedError


def metrics_by_source(y_true: np.ndarray, y_pred: np.ndarray,
                      sources: list[str],
                      class_names: list[str]) -> list[dict]:
    """Accuracy và macro F1 tính RIÊNG trên từng nguồn, cộng một hàng ALL.

    Đây là bảng giá trị nhất của báo cáo. Nó trả lời câu hỏi mà một con số
    accuracy tổng không trả lời được: mô hình có thật sự tổng quát hoá, hay chỉ
    học nền của grassknoted?

    Nếu accuracy trên grassknoted là 99% mà trên self_collected chỉ 60%, thì mô
    hình đang học nền. Đó không phải thất bại - đó là một phát hiện, và việc
    nhóm đo được nó chứng minh phần tự thu thập dữ liệu có tác dụng thật.

    Ghi ra outputs/runs/<run_id>/metrics_by_source.csv.
    """
    raise NotImplementedError


def first_epoch_reaching(history_path: Path, column: str,
                         threshold: float) -> int | None:
    """Epoch đầu tiên mà cột `column` đạt `threshold`, None nếu chưa bao giờ đạt.

    Dùng cho hàng "Epoch đầu tiên đạt val_acc >= 80%" của bảng so sánh - chỉ số
    đo TỐC ĐỘ HỘI TỤ, nơi pretrain thắng rõ nhất. Chỉ xem accuracy cuối thì
    không thấy.
    """
    raise NotImplementedError
