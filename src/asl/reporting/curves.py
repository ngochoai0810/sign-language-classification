"""Biểu đồ loss và accuracy theo epoch, train vs validation.

Spec: docs/specs/04-evaluation.md mục 1
"""

from __future__ import annotations

from pathlib import Path


def plot_curves(history_path: Path, out_path: Path,
                run_id: str, best_epoch: int,
                best_val_acc: float) -> Path:
    """Figure hai panel cạnh nhau: loss bên trái, accuracy bên phải.

    Yêu cầu:
      - train nét liền, validation nét đứt (phân biệt được khi in đen trắng)
      - đường dọc tại best_epoch, chú thích "best epoch = N (val_acc = X%)"
      - trục x là epoch bắt đầu từ 1, không từ 0
      - title ghi run_id, để không lẫn hình của hai mô hình

    Cách đọc (để trả lời vấn đáp):
      hai đường accuracy lên cùng nhau, khoảng cách nhỏ -> học tốt
      train tăng tiếp, val đi ngang hoặc giảm        -> OVERFITTING
      val loss giảm rồi tăng từ epoch N               -> overfit từ epoch N
      cả hai đường thấp và phẳng                      -> underfitting
    """
    raise NotImplementedError


def generalization_gap(history_path: Path, epoch: int) -> float:
    """train_acc - val_acc tại một epoch. Thước đo định lượng của overfitting."""
    raise NotImplementedError
