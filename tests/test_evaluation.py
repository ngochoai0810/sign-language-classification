"""Kiểm phần đánh giá và so sánh - những thứ sai ÂM THẦM mà vẫn ra bảng đẹp.

Không cần dataset, torch hay config thật: chỉ dùng mảng numpy và file tạm.

Spec: docs/specs/04-evaluation.md
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl.engine.metrics import (first_epoch_reaching, metrics_by_source,  # noqa: E402
                                per_class_f1)
from asl.reporting.compare import (UnfairComparisonError, build_comparison,  # noqa: E402
                                   check_fair_comparison, write_comparison)
from asl.reporting.confusion import top_confusions  # noqa: E402
from asl.reporting.curves import generalization_gap  # noqa: E402

CLASSES = ["A", "B", "C"]


def _write_history(path: Path, val_accs: list[float]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                    "lr", "epoch_time_s"])
        for i, v in enumerate(val_accs, start=1):
            w.writerow([i, 1.0 / i, min(1.0, v + 0.05), 1.1 / i, v, 0.001, 10.0])
    return path


def test_first_epoch_reaching(tmp_path):
    h = _write_history(tmp_path / "history.csv", [0.3, 0.79, 0.80, 0.9])
    assert first_epoch_reaching(h, "val_acc", 0.80) == 3  # >= chứ không phải >
    assert first_epoch_reaching(h, "val_acc", 0.95) is None
    with pytest.raises(KeyError):
        first_epoch_reaching(h, "khong_co", 0.5)


def test_generalization_gap_is_train_minus_val(tmp_path):
    h = _write_history(tmp_path / "history.csv", [0.5, 0.7])
    assert generalization_gap(h, 2) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        generalization_gap(h, 9)


def test_top_confusions_orientation_and_order():
    # 4 ảnh thật A bị đoán thành B, 1 ảnh thật B bị đoán thành A
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 2])
    y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 2])
    rows = top_confusions(y_true, y_pred, CLASSES, n=5)
    assert rows[0] == {"true_class": "A", "pred_class": "B", "count": 4,
                       "pct_of_true_class": 80.0}  # HÀNG = thật, CỘT = đoán
    assert rows[1]["true_class"] == "B" and rows[1]["pred_class"] == "A"
    assert all(r["true_class"] != r["pred_class"] for r in rows)


def test_metrics_by_source_splits_and_has_all_row(tmp_path):
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 1, 2, 0])  # nguồn "b" sai hết
    src = ["a", "a", "a", "b", "b", "b"]
    out = tmp_path / "m.csv"
    rows = metrics_by_source(y_true, y_pred, src, CLASSES, out_path=out)
    by = {r["source"]: r for r in rows}
    assert by["a"]["accuracy"] == 1.0 and by["b"]["accuracy"] == 0.0
    assert by["ALL"]["n_test"] == 6 and by["ALL"]["accuracy"] == 0.5
    assert rows[-1]["source"] == "ALL"
    assert out.read_text(encoding="utf-8").startswith("source,n_test,accuracy")
    with pytest.raises(ValueError):
        metrics_by_source(y_true, y_pred, src[:-1], CLASSES)


def test_per_class_f1_keeps_all_classes_even_if_absent():
    f1 = per_class_f1(np.array([0, 0]), np.array([0, 0]), CLASSES)
    assert list(f1) == CLASSES and f1["A"] == 1.0 and f1["C"] == 0.0


def _make_run(root: Path, name: str, *, pretrained: bool, seed: int = 42,
              batch_size: int = 32, rotate: int = 15, sha: str = "abc",
              test_acc: float = 0.9) -> Path:
    run = root / name
    run.mkdir(parents=True)
    cfg = {"project": {"seed": seed},
           "training": {"epochs": 25, "batch_size": batch_size,
                        "lr": 1e-4 if pretrained else 1e-3},
           "model": {"pretrained": pretrained},
           "data": {"img_size": 224, "classes": CLASSES,
                    "augment": {"rotate": {"limit": rotate, "p": 0.7}}},
           "split_manifest_sha256": sha}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({
        "run_id": name, "pretrained": pretrained, "test_accuracy": test_acc,
        "test_macro_f1": test_acc - 0.01, "n_params_total": 11188058,
        "best_epoch": 20, "train_time_s": 1500.0,
        "test_acc_self_collected": None, "first_epoch_val_acc_ge_80": None,
        "generalization_gap": 0.031}), encoding="utf-8")
    return run


def test_fair_pair_passes_even_though_lr_and_pretrained_differ(tmp_path):
    a = _make_run(tmp_path, "scratch", pretrained=False)
    b = _make_run(tmp_path, "pre", pretrained=True)
    check_fair_comparison([a, b])  # không raise


@pytest.mark.parametrize("kwargs, expected_key", [
    ({"seed": 7}, "project.seed"),
    ({"batch_size": 16}, "training.batch_size"),
    ({"rotate": 30}, "data.augment.rotate.limit"),
    ({"sha": "khac"}, "split_manifest_sha256"),
])
def test_unfair_pair_names_the_key_and_both_values(tmp_path, kwargs, expected_key):
    a = _make_run(tmp_path, "scratch", pretrained=False)
    b = _make_run(tmp_path, "pre", pretrained=True, **kwargs)
    with pytest.raises(UnfairComparisonError) as exc:
        check_fair_comparison([a, b])
    msg = str(exc.value)
    assert expected_key in msg and "scratch" in msg and "pre" in msg


def test_comparison_puts_scratch_left_regardless_of_input_order(tmp_path):
    a = _make_run(tmp_path, "scratch", pretrained=False, test_acc=0.80)
    b = _make_run(tmp_path, "pre", pretrained=True, test_acc=0.95)
    rows = build_comparison([b, a])  # cố ý đảo thứ tự
    assert rows[0]["scratch"] == "80.00" and rows[0]["pretrained"] == "95.00"
    assert len(rows) == 8  # 5 hàng đề bài + 3 hàng thêm
    assert rows[6]["pretrained"] == "chưa đạt"
    md, csv_path = write_comparison(rows, tmp_path / "c.md", tmp_path / "c.csv")
    assert md.read_text(encoding="utf-8").count("\n") == 10  # header + sep + 8
    assert csv_path.exists()


def test_two_pretrained_runs_are_rejected(tmp_path):
    a = _make_run(tmp_path, "p1", pretrained=True)
    b = _make_run(tmp_path, "p2", pretrained=True)
    with pytest.raises(UnfairComparisonError):
        build_comparison([a, b])


def test_missing_metrics_gives_actionable_hint(tmp_path):
    a = _make_run(tmp_path, "scratch", pretrained=False)
    b = _make_run(tmp_path, "pre", pretrained=True)
    (b / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError, match="03_evaluate.py"):
        build_comparison([a, b])


def test_source_macro_f1_ignores_classes_absent_from_that_source():
    # Nguồn "a" chỉ có ảnh A; một ảnh bị đoán nhầm sang C
    rows = metrics_by_source(np.array([0, 0]), np.array([0, 2]), ["a", "a"],
                             CLASSES)
    assert rows[0]["macro_f1"] == pytest.approx(2 / 3)
