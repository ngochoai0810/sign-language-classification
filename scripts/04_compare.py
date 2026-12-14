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

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from asl.config import project_root, setup_logging
from asl.reporting.compare import (build_comparison, check_fair_comparison,
                                   write_comparison)


def main() -> None:
    p = argparse.ArgumentParser(description="Bảng so sánh hai mô hình")
    p.add_argument("--runs", required=True, help="hai folder run, cách nhau dấu phẩy")
    p.add_argument("--out-dir", type=Path, default=project_root() / "outputs")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    runs = [Path(r.strip()) for r in a.runs.split(",")]
    check_fair_comparison(runs)
    md, _ = write_comparison(build_comparison(runs), a.out_dir / "comparison.md",
                             a.out_dir / "comparison.csv")
    print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
