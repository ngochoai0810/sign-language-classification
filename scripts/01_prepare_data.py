"""Ingest -> clean -> merge -> split + pre-resize.

CLI mỏng: chỉ parse args, load config, gọi vào asl.data.
Spec: docs/specs/01-data-pipeline.md

Ví dụ:
    python scripts/01_prepare_data.py --config configs/smoke.yaml
    python scripts/01_prepare_data.py --config configs/base.yaml

Tham số:
    --config        BẮT BUỘC
    --skip-ingest   dùng lại data/interim/merged đã có
    --force         ghi đè data/processed nếu đã tồn tại

Sinh ra:
    data/processed/{train,val,test}/<class>/
    data/interim/split_manifest.csv
    data/interim/clean_report.csv
    data/interim/ingest_report.csv
"""

import _bootstrap  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
