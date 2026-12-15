"""Kiểm phần đánh giá và so sánh bằng dữ liệu nhỏ sinh tạm.

Spec: docs/specs/04-evaluation.md
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl.engine.metrics import macro_f1, metrics_by_source  # noqa: E402
from asl.reporting.compare import UnfairComparisonError, check_fair_comparison  # noqa: E402
from asl.reporting.confusion import top_confusions  # noqa: E402


def test_metrics_by_source_va_top_confusions():
    y_true, y_pred = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    rows = metrics_by_source(y_true, y_pred, ["a", "a", "b", "b"], ["M", "N"])
    assert [(r["source"], r["accuracy"]) for r in rows] == [("a", 0.5), ("b", 1.0), ("ALL", 0.75)]
    assert macro_f1(y_true[2:], y_pred[2:]) == 1.0  # class vắng mặt không kéo F1 xuống
    assert top_confusions(y_true, y_pred, ["M", "N"])[0] == {
        "true_class": "M", "pred_class": "N", "count": 1, "pct_of_true_class": 50.0}


def test_tu_choi_so_sanh_khi_lech_seed(tmp_path):
    base = {"manifest_sha256": "x", "project": {"seed": 42},
            "training": {"epochs": 25, "batch_size": 32},
            "data": {"img_size": 128, "augment": {}, "classes": ["A"]}}
    runs = []
    for name, seed in (("a", 42), ("b", 7)):
        run = tmp_path / name
        run.mkdir()
        base["project"]["seed"] = seed
        (run / "config.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
        runs.append(run)
    with pytest.raises(UnfairComparisonError, match="project.seed"):
        check_fair_comparison(runs)
def test_write_comparison_accepts_numeric_measurements(tmp_path):
    from asl.reporting.compare import write_comparison

    rows = [{'Model': 'MobileNetV2', 'Accuracy': 97.5, 'Params': 2257178, 'Other': None}]
    markdown, csv_path = write_comparison(rows, tmp_path / 'table.md', tmp_path / 'table.csv')
    assert '| MobileNetV2 | 97.5 | 2257178 |  |' in markdown.read_text(encoding='utf-8')
    assert 'MobileNetV2,97.5,2257178,' in csv_path.read_text(encoding='utf-8-sig')
