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

import _bootstrap  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
