"""Bảng so sánh hai mô hình, dán thẳng vào báo cáo.

CLI mỏng: gọi asl.reporting.compare.
Spec: docs/specs/04-evaluation.md mục 6

Ví dụ:
    python scripts/04_compare.py --runs outputs/runs/resnet18_scratch_20261129-1430,outputs/runs/resnet18_pretrained_20261129-1515

Tham số:
    --runs      BẮT BUỘC, danh sách folder run cách nhau bằng dấu phẩy
    --out-dir   mặc định outputs/

TRƯỚC KHI in bất cứ thứ gì, kiểm checklist so sánh công bằng ở
docs/specs/03-training.md mục 7. Lệch một dòng thì BÁO LỖI và in ra dòng nào
lệch, giá trị mỗi bên là gì - không in bảng.

Sinh ra outputs/comparison.md và outputs/comparison.csv.
"""

import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

from asl.reporting.compare import (UnfairComparisonError, build_comparison,
                                   check_fair_comparison, write_comparison)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", required=True,
                   help="hai folder run cách nhau bằng dấu phẩy")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"),
                   help="mặc định outputs/")
    args = p.parse_args()

    run_dirs = [Path(s.strip()) for s in args.runs.split(",") if s.strip()]
    try:
        check_fair_comparison(run_dirs)
        rows = build_comparison(run_dirs)
    except UnfairComparisonError as exc:
        sys.exit(f"UnfairComparisonError: {exc}")
    md, csv_ = write_comparison(rows, args.out_dir / "comparison.md",
                                args.out_dir / "comparison.csv")
    print(md.read_text(encoding="utf-8"))
    print(f"đã ghi {md} và {csv_}")


if __name__ == "__main__":
    main()
