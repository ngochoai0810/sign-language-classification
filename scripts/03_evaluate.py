"""Đánh giá một run trên tập test, sinh mọi hình và bảng cho báo cáo.

CLI mỏng: gọi asl.reporting.evaluate (dùng asl.engine.metrics và asl.reporting).
Spec: docs/specs/04-evaluation.md

Ví dụ:
    python scripts/03_evaluate.py --run outputs/runs/resnet18_scratch_20261129-1430

Tham số:
    --run       BẮT BUỘC, folder của run
    --ckpt      mặc định <run>/best.pth
    --config    tuỳ chọn; dùng config này cho đường dẫn dữ liệu thay vì config
                lưu trong checkpoint (khi train ở máy khác)
    --device    cuda hoặc cpu, mặc định tự chọn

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

import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

from asl.config import setup_logging
from asl.reporting.evaluate import evaluate_run


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True, help="folder outputs/runs/<run_id>")
    p.add_argument("--ckpt", type=Path, default=None, help="mặc định <run>/best.pth")
    p.add_argument("--config", type=Path, default=None,
                   help="config dùng cho đường dẫn dữ liệu (mặc định: cfg trong checkpoint)")
    p.add_argument("--device", default=None, help="cuda hoặc cpu, mặc định tự chọn")
    args = p.parse_args()

    setup_logging(args.run / "eval.log")
    m = evaluate_run(args.run, args.ckpt, args.config, args.device)
    print(f"{m['run_id']}: test accuracy {m['test_accuracy'] * 100:.2f}% | "
          f"macro F1 {m['test_macro_f1']:.4f} | best epoch {m['best_epoch']}")
    print(f"đã ghi kết quả vào {args.run}")


if __name__ == "__main__":
    main()
