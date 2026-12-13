"""Biểu đồ loss và accuracy theo epoch, train vs validation.

Spec: docs/specs/04-evaluation.md mục 1
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # không cần màn hình; chạy được trên Colab và máy chủ
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from asl.engine.metrics import read_history  # noqa: E402

logger = logging.getLogger(__name__)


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

    Args:
        history_path: history.csv của run.
        out_path: Nơi ghi PNG.
        run_id: Ghi vào title.
        best_epoch: Epoch của best.pth (đánh số từ 1, như cột epoch).
        best_val_acc: val_acc tại best_epoch, trong [0, 1].

    Returns:
        out_path.
    """
    rows = read_history(history_path)
    epochs = [r["epoch"] for r in rows]
    label = f"best epoch = {best_epoch} (val_acc = {best_val_acc * 100:.2f}%)"

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = ((ax_loss, "loss", "Loss"), (ax_acc, "acc", "Accuracy"))
    for ax, key, title in panels:
        ax.plot(epochs, [r[f"train_{key}"] for r in rows], "-", color="#1f4e79",
                linewidth=2, marker="o", markersize=3, label="train")
        ax.plot(epochs, [r[f"val_{key}"] for r in rows], "--", color="#c0504d",
                linewidth=2, marker="s", markersize=3, label="validation")
        ax.axvline(best_epoch, color="0.35", linestyle=":", linewidth=1.5,
                   label=label)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(min(epochs) - 0.5, max(epochs) + 0.5)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=9)
    ax_loss.set_ylabel("loss")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(top=1.01)
    fig.suptitle(run_id, fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("đã ghi %s", out_path)
    return out_path


def generalization_gap(history_path: Path, epoch: int) -> float:
    """train_acc - val_acc tại một epoch. Thước đo định lượng của overfitting.

    Trả về tỉ lệ trong [-1, 1] (0.03 = train hơn val 3 điểm phần trăm).
    """
    for r in read_history(history_path):
        if r["epoch"] == epoch:
            return float(r["train_acc"] - r["val_acc"])
    raise ValueError(f"history.csv không có epoch {epoch}")
