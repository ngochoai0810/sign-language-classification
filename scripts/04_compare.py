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


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
