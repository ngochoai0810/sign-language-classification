"""Ma trận nhầm lẫn, danh sách cặp hay nhầm, và lưới ảnh dự đoán sai.

Spec: docs/specs/04-evaluation.md mục 2
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

logger = logging.getLogger(__name__)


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
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    cm = np.nan_to_num(cm)  # class không có ảnh thật nào -> hàng 0/0 = nan -> 0

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0,
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"fontsize": 6}, linewidths=0.3, linecolor="0.9",
                cbar_kws={"label": "tỉ lệ trên mỗi hàng"}, ax=ax)
    ax.set_xlabel("Nhãn dự đoán (cột)")
    ax.set_ylabel("Nhãn thật (hàng)")
    ax.set_title(f"Ma trận nhầm lẫn (normalize theo hàng) - {run_id}")
    plt.setp(ax.get_xticklabels(), rotation=0)
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("đã ghi %s", out_path)
    return out_path


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray,
                   class_names: list[str], n: int = 10) -> list[dict]:
    """n cặp (nhãn thật, dự đoán) sai nhiều nhất.

    Cột: true_class, pred_class, count, pct_of_true_class.

    Với ASL, các cặp dễ nhầm theo hình dạng tay: M/N/S/T (đều là nắm tay với
    ngón cái ở vị trí khác nhau), A/E/S, K/V, D/I/J, U/V/R. Nếu kết quả ra đúng
    những cặp này thì mô hình đang nhầm một cách HỢP LÝ, và đó là nội dung
    nhận xét tốt cho báo cáo.

    `pct_of_true_class` là phần trăm (0-100) so với số ảnh thật của class đó.
    Cặp bằng nhau về count được xếp theo pct giảm dần, rồi theo tên.
    """
    k = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    totals = cm.sum(axis=1)
    pairs = [
        (i, j, int(cm[i, j]))
        for i in range(k) for j in range(k)
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda p: (-p[2], -p[2] / totals[p[0]],
                              class_names[p[0]], class_names[p[1]]))
    return [
        {
            "true_class": class_names[i],
            "pred_class": class_names[j],
            "count": c,
            "pct_of_true_class": round(100.0 * c / totals[i], 2),
        }
        for i, j, c in pairs[:n]
    ]


def write_top_confusions_csv(rows: list[dict], out_path: Path) -> Path:
    """Ghi top_confusions.csv với đúng 4 cột true_class, pred_class, count, pct."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["true_class", "pred_class", "count",
                                          "pct_of_true_class"])
        w.writeheader()
        w.writerows(rows)
    return out_path


def _read_rgb(path: Path) -> np.ndarray | None:
    """Đọc ảnh RGB; dùng imdecode để đường dẫn có dấu tiếng Việt vẫn đọc được."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_error_grid(image_paths: list[Path], y_true: np.ndarray,
                    y_pred: np.ndarray, class_names: list[str],
                    out_path: Path, n: int = 16) -> Path:
    """Lưới n ảnh bị dự đoán sai, title mỗi ảnh ghi "thật X -> đoán Y".

    `image_paths`, `y_true`, `y_pred` song song nhau (toàn bộ test set); hàm tự
    lọc ra các ảnh sai và lấy n ảnh đầu. Nếu ít hơn n ảnh sai thì vẽ hết số có.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if not (len(image_paths) == len(y_true) == len(y_pred)):
        raise ValueError(
            f"độ dài lệch nhau: paths={len(image_paths)}, "
            f"y_true={len(y_true)}, y_pred={len(y_pred)}")

    wrong = np.flatnonzero(y_true != y_pred)
    shown: list[tuple[np.ndarray, int]] = []
    for idx in wrong:
        img = _read_rgb(Path(image_paths[idx]))
        if img is None:
            logger.warning("không đọc được ảnh %s, bỏ qua", image_paths[idx])
            continue
        shown.append((img, int(idx)))
        if len(shown) == n:
            break

    cols = 4
    rows = max(1, math.ceil(max(len(shown), 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (img, idx) in zip(axes.ravel(), shown):
        ax.imshow(img)
        ax.set_title(f"thật {class_names[y_true[idx]]} -> "
                     f"đoán {class_names[y_pred[idx]]}",
                     fontsize=9, color="#c00000")
    if not shown:
        axes[0, 0].text(0.5, 0.5, "Không có ảnh nào bị đoán sai",
                        ha="center", va="center", transform=axes[0, 0].transAxes)
    fig.suptitle(f"{len(shown)} trong {len(wrong)} ảnh bị dự đoán sai",
                 fontweight="bold")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("đã ghi %s", out_path)
    return out_path
