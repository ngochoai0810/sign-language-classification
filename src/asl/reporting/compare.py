"""Bảng so sánh hai mô hình, và kiểm điều kiện so sánh công bằng.

Spec: docs/specs/04-evaluation.md mục 6, docs/specs/03-training.md mục 7
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_MISSING = "<không có>"

# (nhãn hiển thị, đường dẫn key trong config.yaml của run)
_FAIR_KEYS: list[tuple[str, tuple[str, ...]]] = [
    ("project.seed", ("project", "seed")),
    ("training.epochs", ("training", "epochs")),
    ("training.batch_size", ("training", "batch_size")),
    ("data.img_size", ("data", "img_size")),
    ("data.augment", ("data", "augment")),
    ("data.classes", ("data", "classes")),
]


class UnfairComparisonError(Exception):
    """Hai run không đủ điều kiện để đem so sánh với nhau."""


def _get(d: dict, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return _MISSING
        d = d[key]
    return d


def _find_key(d: Any, key: str) -> Any:
    """Tìm `key` ở bất kỳ độ sâu nào của dict lồng nhau, _MISSING nếu không có."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            found = _find_key(v, key)
            if found is not _MISSING:
                return found
    return _MISSING


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}; list và giá trị thường giữ nguyên."""
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def _load_config_dict(run_dir: Path) -> dict:
    path = run_dir / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"không tìm thấy {path}\n"
            f"  config.yaml do scripts/02_train.py sinh ra trong mỗi run")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"không tìm thấy {path}\n"
            f"  chạy trước: python scripts/03_evaluate.py --run {run_dir}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def check_fair_comparison(run_dirs: list[Path]) -> None:
    """Kiểm checklist ở docs/specs/03-training.md mục 7 TRƯỚC KHI in bảng.

    Mọi dòng phải giống nhau giữa các run:
        split_manifest_sha256, project.seed, training.epochs,
        training.batch_size, data.img_size, data.augment (toàn khối),
        data.classes

    Được phép khác: training.lr và model.pretrained - đó chính là biến ta đang
    so sánh.

    SHA-256 của manifest được tìm trong config.yaml của run (ở bất kỳ độ sâu
    nào); nếu không có thì lấy từ metrics.json.

    Raises:
        UnfairComparisonError: Nêu rõ key nào lệch và giá trị mỗi bên là gì.

    Bảng so sánh của hai run khác dữ liệu là bảng vô nghĩa, và đây đúng là loại
    lỗi mà một bảng đẹp sẽ che mất.
    """
    run_dirs = [Path(d) for d in run_dirs]
    if len(run_dirs) < 2:
        raise UnfairComparisonError(
            f"cần ít nhất 2 run để so sánh, nhận được {len(run_dirs)}")

    values: dict[str, list[Any]] = {label: [] for label, _ in _FAIR_KEYS}
    values["split_manifest_sha256"] = []
    for run_dir in run_dirs:
        cfg = _load_config_dict(run_dir)
        for label, path in _FAIR_KEYS:
            values[label].append(_get(cfg, path))
        sha = _find_key(cfg, "split_manifest_sha256")
        if sha is _MISSING:
            sha = _find_key(_load_metrics(run_dir), "split_manifest_sha256")
        values["split_manifest_sha256"].append(sha)

    problems: list[str] = []
    for label, vals in values.items():
        if not (any(v == _MISSING for v in vals) or any(v != vals[0] for v in vals[1:])):
            continue
        if all(isinstance(v, dict) for v in vals):  # khối lồng nhau: chỉ nêu khoá lệch
            flat = [_flatten(v, label) for v in vals]
            for key in sorted(set().union(*flat)):
                kv = [f.get(key, _MISSING) for f in flat]
                if any(x != kv[0] for x in kv[1:]):
                    detail = "\n".join(f"      {d.name}: {x!r}"
                                       for d, x in zip(run_dirs, kv))
                    problems.append(f"  - {key} lệch hoặc thiếu:\n{detail}")
            continue
        detail = "\n".join(f"      {d.name}: {v!r}" for d, v in zip(run_dirs, vals))
        problems.append(f"  - {label} lệch hoặc thiếu:\n{detail}")
    if problems:
        raise UnfairComparisonError(
            "hai run không so sánh công bằng được, không in bảng.\n"
            + "\n".join(problems)
            + "\n  Sửa config rồi train lại run bị lệch "
              "(xem docs/specs/03-training.md mục 7).")


def _order_runs(run_dirs: list[Path], metrics: list[dict]) -> tuple[int, int]:
    """Trả về (chỉ số run scratch, chỉ số run pretrain)."""
    if len(run_dirs) != 2:
        raise UnfairComparisonError(
            f"bảng so sánh có đúng 2 cột (scratch và pretrain), nhận {len(run_dirs)} run")
    flags = [bool(m.get("pretrained")) for m in metrics]
    if flags[0] == flags[1]:
        kind = "đều pretrain" if flags[0] else "đều không pretrain"
        raise UnfairComparisonError(
            f"hai run {kind}; cần một run scratch và một run pretrain "
            f"({run_dirs[0].name}, {run_dirs[1].name})")
    scratch = flags.index(False)
    return scratch, 1 - scratch


def _fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}"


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

    Cột A luôn là mô hình tự build (không pretrain), cột B là mô hình pretrain,
    bất kể thứ tự truyền vào.

    Returns:
        Danh sách {"metric", "scratch", "pretrained"}, giá trị đã định dạng chuỗi.
    """
    run_dirs = [Path(d) for d in run_dirs]
    metrics = [_load_metrics(d) for d in run_dirs]
    a, b = _order_runs(run_dirs, metrics)
    ma, mb = metrics[a], metrics[b]

    def row(name: str, fmt) -> dict:
        return {"metric": name, "scratch": fmt(ma), "pretrained": fmt(mb)}

    def first80(m: dict) -> str:
        e = m.get("first_epoch_val_acc_ge_80")
        return "chưa đạt" if e is None else str(e)

    def gap(m: dict) -> str:
        g = m.get("generalization_gap")
        return "n/a" if g is None else f"{g * 100:+.2f} điểm %"

    return [
        row("Test accuracy (%)", lambda m: _pct(m["test_accuracy"])),
        row("F1-score trung bình (macro)", lambda m: f"{m['test_macro_f1']:.4f}"),
        row("Số tham số", lambda m: f"{m['n_params_total']:,}"),
        row("Epoch tốt nhất", lambda m: str(m["best_epoch"])),
        row("Thời gian train", lambda m: _fmt_time(m["train_time_s"])),
        row("Accuracy trên ảnh tự chụp (%)",
            lambda m: _pct(m.get("test_acc_self_collected"))),
        row("Epoch đầu tiên đạt val_acc >= 80%", first80),
        row("Generalization gap (train_acc - val_acc ở best epoch)", gap),
    ]


def write_comparison(rows: list[dict], md_path: Path,
                     csv_path: Path) -> tuple[Path, Path]:
    """Ghi outputs/comparison.md (dán thẳng vào báo cáo) và comparison.csv."""
    md_path, csv_path = Path(md_path), Path(csv_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    head = ("Chỉ số", "Mô hình tự build (không pretrain)", "Mô hình pretrain")
    lines = [f"| {head[0]} | {head[1]} | {head[2]} |", "|---|---|---|"]
    lines += [f"| {r['metric']} | {r['scratch']} | {r['pretrained']} |"
              for r in rows]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([r["metric"], r["scratch"], r["pretrained"]] for r in rows)
    logger.info("đã ghi %s và %s", md_path, csv_path)
    return md_path, csv_path
