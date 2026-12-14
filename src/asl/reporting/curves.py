"""Biểu đồ loss và accuracy theo epoch, train vs validation.

Spec: docs/specs/04-evaluation.md mục 1
"""

from __future__ import annotations

from matplotlib.ticker import MaxNLocator
from matplotlib.figure import Figure
import pandas as pd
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
    h = pd.read_csv(history_path)
    fig = Figure(figsize=(12, 4.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, key, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(h["epoch"], h[f"train_{key}"], "-", label="train")
        ax.plot(h["epoch"], h[f"val_{key}"], "--", label="validation")
        ax.axvline(best_epoch, color="gray", linestyle=":")
        ax.set(title=title, xlabel="epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    axes[1].annotate(f"best epoch = {best_epoch} (val_acc = {best_val_acc:.1%})",
                     xy=(0.98, 0.02), xycoords="axes fraction", ha="right")
    fig.suptitle(run_id)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def generalization_gap(history_path: Path, epoch: int) -> float:
    """train_acc - val_acc tại một epoch. Thước đo định lượng của overfitting."""
    h = pd.read_csv(history_path)
    row = h[h["epoch"] == epoch]
    if row.empty:
        raise ValueError(f"history không có epoch {epoch}: {history_path}")
    return float(row["train_acc"].iloc[-1] - row["val_acc"].iloc[-1])
