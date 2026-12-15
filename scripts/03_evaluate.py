"""Đánh giá một run trên tập test, sinh mọi hình và bảng cho báo cáo.

CLI mỏng: gọi asl.engine.metrics và asl.reporting.
Spec: docs/specs/04-evaluation.md

Ví dụ:
    python scripts/03_evaluate.py --run outputs/runs/resnet18_scratch_20261129-1430

Tham số:
    --run       BẮT BUỘC, folder của run
    --ckpt      mặc định <run>/best.pth

Sinh ra trong <run>/:
    figures/curves.png
    figures/confusion_matrix.png
    figures/error_grid.png
    classification_report.txt
    metrics.json
    metrics_by_source.csv
    top_confusions.csv

Test set chạy ĐÚNG MỘT LẦN, dùng best.pth. Không xem kết quả test rồi quay lại
chỉnh hyperparameter - đó là việc của validation.
"""

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from asl.config import set_seed, setup_logging
from asl.reporting.evaluate import evaluate_run


def main() -> None:
    p = argparse.ArgumentParser(description="Đánh giá một run trên tập test")
    p.add_argument("--run", required=True, type=Path, help="folder của run")
    p.add_argument("--ckpt", type=Path, help="mặc định <run>/best.pth")
    p.add_argument("--manifest", type=Path,
                   help="split_manifest.csv, khi đánh giá trên máy khác máy train")
    p.add_argument("--selected-test", action="store_true",
                   help="Đánh giá phiên bản test sau lọc đã khai báo trong preparation.json")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    set_seed(42)
    r = evaluate_run(a.run, a.ckpt, a.manifest, selected_test=a.selected_test)
    print(f"test_accuracy {r['test_accuracy']:.4f} | macro_f1 {r['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
