"""Ma trận nhầm lẫn, danh sách cặp hay nhầm, và lưới ảnh dự đoán sai.

Spec: docs/specs/04-evaluation.md mục 2
"""

from __future__ import annotations

from PIL import Image
from sklearn.metrics import confusion_matrix
from matplotlib.figure import Figure
import seaborn as sns
from pathlib import Path

import numpy as np


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          class_names: list[str], out_path: Path,
                          run_id: str) -> Path:
    """Heatmap 26x26, normalize theo HÀNG.

    Yêu cầu:
      - normalize="true" để mỗi hàng cộng lại bằng 1, đọc được dù class không đều
      - annot số, fmt=".2f", cmap="Blues"
      - hai trục ghi đủ 26 nhãn chữ
      - figsize=(12, 10) để 26x26 ô vẫn đọc được trong báo cáo

    Cách đọc (sẽ bị hỏi):
      HÀNG = nhãn thật. CỘT = nhãn dự đoán.
      Đường chéo là dự đoán đúng.
      Ô (hàng i, cột j) ngoài đường chéo: ảnh thật là i nhưng mô hình đoán j.
      Một hàng nhạt đều: class đó mô hình gần như không nhận được.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)),
                          normalize="true")
    fig = Figure(figsize=(12, 10), layout="constrained")
    ax = fig.subplots()
    sns.heatmap(cm, ax=ax, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                annot_kws={"size": 6}, xticklabels=class_names,
                yticklabels=class_names, square=True)
    ax.set(title=f"Ma trận nhầm lẫn - {run_id}", xlabel="Dự đoán", ylabel="Nhãn thật")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray,
                   class_names: list[str], n: int = 10) -> list[dict]:
    """n cặp (nhãn thật, dự đoán) sai nhiều nhất.

    Cột: true_class, pred_class, count, pct_of_true_class.

    Với ASL, các cặp dễ nhầm theo hình dạng tay: M/N/S/T (đều là nắm tay với
    ngón cái ở vị trí khác nhau), A/E/S, K/V, D/I/J, U/V/R. Nếu kết quả ra đúng
    những cặp này thì mô hình đang nhầm một cách HỢP LÝ, và đó là nội dung
    nhận xét tốt cho báo cáo.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    totals = cm.sum(axis=1)
    pairs = [(int(cm[i, j]), i, j) for i in range(len(class_names))
             for j in range(len(class_names)) if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [{"true_class": class_names[i], "pred_class": class_names[j],
             "count": c, "pct_of_true_class": round(100 * c / totals[i], 2)}
            for c, i, j in pairs[:n]]


def plot_error_grid(image_paths: list[Path], y_true: np.ndarray,
                    y_pred: np.ndarray, class_names: list[str],
                    out_path: Path, n: int = 16) -> Path:
    """Lưới n ảnh bị dự đoán sai, title mỗi ảnh ghi "thật X -> đoán Y"."""
    wrong = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))[:n]
    cols = 4
    rows = max(1, -(-len(wrong) // cols))
    fig = Figure(figsize=(3 * cols, 3.2 * rows), layout="constrained")
    axes = np.atleast_2d(fig.subplots(rows, cols))
    for ax in axes.flat:
        ax.axis("off")
    for ax, k in zip(axes.flat, wrong):
        with Image.open(image_paths[k]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"thật {class_names[y_true[k]]} -> đoán {class_names[y_pred[k]]}")
    if not len(wrong):
        fig.suptitle("Không có ảnh nào bị đoán sai")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    return out_path
