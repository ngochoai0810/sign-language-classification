"""Accuracy, macro F1, classification report, và accuracy tách theo nguồn.

Spec: docs/specs/03-training.md, docs/specs/04-evaluation.md mục 3 và 4
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

logger = logging.getLogger(__name__)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tỉ lệ dự đoán đúng, trong [0, 1]."""
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Trung bình KHÔNG trọng số qua 26 class - mọi class quan trọng như nhau.

    Chọn macro thay vì weighted vì các class ở đây cân bằng và ta không muốn
    một class nhiều ảnh che lấp class ít ảnh.
    """
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 có trọng số theo số ảnh mỗi class. Chỉ để tham khảo, không dùng so sánh."""
    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: list[str]) -> str:
    """sklearn classification_report với digits=4, ghi nguyên văn ra file.

    `labels` được cố định theo toàn bộ class_names để báo cáo luôn đủ 26 dòng,
    kể cả khi một class không xuất hiện trong y_true lẫn y_pred.
    """
    return classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray,
                 class_names: list[str]) -> dict[str, float]:
    """F1 của từng class, theo đúng thứ tự class_names."""
    scores = f1_score(y_true, y_pred, labels=list(range(len(class_names))),
                      average=None, zero_division=0)
    return {name: float(s) for name, s in zip(class_names, scores)}


def metrics_by_source(y_true: np.ndarray, y_pred: np.ndarray,
                      sources: list[str],
                      class_names: list[str],
                      out_path: Path | None = None) -> list[dict]:
    """Accuracy và macro F1 tính RIÊNG trên từng nguồn, cộng một hàng ALL.

    Đây là bảng giá trị nhất của báo cáo. Nó trả lời câu hỏi mà một con số
    accuracy tổng không trả lời được: mô hình có thật sự tổng quát hoá, hay chỉ
    học nền của grassknoted?

    Nếu accuracy trên grassknoted là 99% mà trên self_collected chỉ 60%, thì mô
    hình đang học nền. Đó không phải thất bại - đó là một phát hiện, và việc
    nhóm đo được nó chứng minh phần tự thu thập dữ liệu có tác dụng thật.

    Args:
        y_true, y_pred: Nhãn thật và dự đoán (chỉ số class), cùng độ dài.
        sources: Nguồn của từng ảnh, song song với y_true.
        class_names: Dùng để kiểm độ dài; không ảnh hưởng số liệu.
        out_path: Nếu có, ghi ra CSV (outputs/runs/<run_id>/metrics_by_source.csv).

    Returns:
        Các hàng {"source", "n_test", "accuracy", "macro_f1"}; hàng cuối là ALL.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    src = np.asarray(sources)
    if not (len(y_true) == len(y_pred) == len(src)):
        raise ValueError(
            f"độ dài lệch nhau: y_true={len(y_true)}, y_pred={len(y_pred)}, "
            f"sources={len(src)}")
    if y_true.size and (y_true.max() >= len(class_names)
                        or y_pred.max() >= len(class_names)):
        raise ValueError(
            f"chỉ số class vượt quá {len(class_names)} class trong class_names")

    rows: list[dict] = []
    for name in sorted(set(src.tolist())):
        mask = src == name
        rows.append({
            "source": name,
            "n_test": int(mask.sum()),
            "accuracy": accuracy(y_true[mask], y_pred[mask]),
            # Chỉ lấy trung bình qua class nguồn này có ảnh thật, để một lần
            # đoán nhầm sang class vắng mặt không thêm một số 0 vào trung bình.
            "macro_f1": float(f1_score(
                y_true[mask], y_pred[mask], labels=np.unique(y_true[mask]),
                average="macro", zero_division=0)),
        })
    rows.append({
        "source": "ALL",
        "n_test": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred) if len(y_true) else 0.0,
        "macro_f1": macro_f1(y_true, y_pred) if len(y_true) else 0.0,
    })

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f, fieldnames=["source", "n_test", "accuracy", "macro_f1"])
            w.writeheader()
            for r in rows:
                w.writerow({**r, "accuracy": f"{r['accuracy']:.6f}",
                            "macro_f1": f"{r['macro_f1']:.6f}"})
        logger.info("đã ghi %s", out_path)
    return rows


def read_history(history_path: Path) -> list[dict[str, float]]:
    """Đọc history.csv thành list các dict số, một dict mỗi epoch."""
    history_path = Path(history_path)
    if not history_path.exists():
        raise FileNotFoundError(
            f"không tìm thấy {history_path}\n"
            f"  history.csv do scripts/02_train.py sinh ra; train xong run đó trước")
    with history_path.open(newline="", encoding="utf-8") as f:
        rows = [{k: float(v) for k, v in r.items() if v not in ("", None)}
                for r in csv.DictReader(f)]
    if not rows:
        raise ValueError(f"{history_path} không có dòng dữ liệu nào")
    for r in rows:
        r["epoch"] = int(r["epoch"])
    return rows


def first_epoch_reaching(history_path: Path, column: str,
                         threshold: float) -> int | None:
    """Epoch đầu tiên mà cột `column` đạt `threshold`, None nếu chưa bao giờ đạt.

    Dùng cho hàng "Epoch đầu tiên đạt val_acc >= 80%" của bảng so sánh - chỉ số
    đo TỐC ĐỘ HỘI TỤ, nơi pretrain thắng rõ nhất. Chỉ xem accuracy cuối thì
    không thấy.
    """
    rows = read_history(history_path)
    if column not in rows[0]:
        raise KeyError(f"history.csv không có cột '{column}'; "
                       f"các cột có: {sorted(rows[0])}")
    for r in rows:
        if r[column] >= threshold:
            return r["epoch"]
    return None
