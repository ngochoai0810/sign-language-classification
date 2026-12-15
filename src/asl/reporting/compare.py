"""Bảng so sánh hai mô hình, và kiểm điều kiện so sánh công bằng.

Spec: docs/specs/04-evaluation.md mục 6, docs/specs/03-training.md mục 7
"""

from __future__ import annotations

import json
import csv
import yaml
from pathlib import Path


class UnfairComparisonError(Exception):
    """Hai run không đủ điều kiện để đem so sánh với nhau."""


def check_fair_comparison(run_dirs: list[Path]) -> None:
    """Kiểm checklist ở docs/specs/03-training.md mục 7 TRƯỚC KHI in bảng.

    Mọi dòng phải giống nhau giữa các run:
        manifest_sha256, project.seed, training.epochs,
        training.batch_size, data.img_size, data.augment (toàn khối),
        data.classes

    Được phép khác: training.lr và model.pretrained - đó chính là biến ta đang
    so sánh.

    Raises:
        UnfairComparisonError: Nêu rõ key nào lệch và giá trị mỗi bên là gì.

    Bảng so sánh của hai run khác dữ liệu là bảng vô nghĩa, và đây đúng là loại
    lỗi mà một bảng đẹp sẽ che mất.
    """
    keys = ["manifest_sha256", "project.seed", "training.epochs",
            "training.batch_size", "data.img_size", "data.augment", "data.classes"]
    configs = []
    for run in run_dirs:
        path = Path(run) / "config.yaml"
        configs.append(yaml.safe_load(path.read_text(encoding="utf-8")))
    problems = []
    for key in keys:
        values = []
        for cfg in configs:
            node = cfg
            for part in key.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            values.append(node)
        if any(v is None for v in values) or any(v != values[0] for v in values):
            detail = "; ".join(f"{Path(r).name}={v!r}" for r, v in zip(run_dirs, values))
            problems.append(f"  {key}: {detail}")
    if problems:
        raise UnfairComparisonError("Hai run không so sánh được:\n" + "\n".join(problems))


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
    metrics = [json.loads((Path(r) / "metrics.json").read_text(encoding="utf-8"))
               for r in run_dirs]
    if sorted(bool(m["pretrained"]) for m in metrics) != [False, True]:
        raise UnfairComparisonError("Cần đúng 1 run tự build và 1 run pretrain.")
    metrics.sort(key=lambda m: bool(m["pretrained"]))

    def pct(v):
        return "không có" if v is None else f"{100 * v:.2f}"

    def duration(seconds):
        m, s = divmod(round(seconds), 60)
        return f"{m} phút {s:02d} giây"

    spec = [
        ("Test accuracy (%)", "test_accuracy", pct),
        ("F1-score trung bình (macro)", "test_macro_f1", lambda v: f"{v:.4f}"),
        ("Số tham số", "n_params_total", lambda v: f"{v:,}"),
        ("Epoch tốt nhất", "best_epoch", str),
        ("Thời gian train", "train_time_s", duration),
        ("Accuracy trên ảnh tự chụp (%)", "accuracy_self_collected", pct),
        ("Epoch đầu tiên đạt val_acc >= 80%", "first_epoch_val_acc_80",
         lambda v: "chưa đạt" if v is None else str(v)),
        ("Generalization gap (train_acc - val_acc ở best epoch)",
         "generalization_gap", lambda v: f"{v:.4f}"),
    ]
    return [{"Chỉ số": label,
             "Mô hình tự build (không pretrain)": fmt(metrics[0].get(key)),
             "Mô hình pretrain": fmt(metrics[1].get(key))}
            for label, key, fmt in spec]


def write_comparison(rows: list[dict], md_path: Path,
                     csv_path: Path) -> tuple[Path, Path]:
    """Ghi outputs/comparison.md (dán thẳng vào báo cáo) và comparison.csv."""
    md_path, csv_path = Path(md_path), Path(csv_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r[h]) if r[h] is not None else "" for h in headers)
              + " |" for r in rows]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return md_path, csv_path
