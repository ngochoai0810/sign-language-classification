"""Train một mô hình theo config.

CLI mỏng: chỉ parse args, set_seed, load config, gọi asl.engine.trainer.fit.
Spec: docs/specs/03-training.md

Ví dụ:
    python scripts/02_train.py --config configs/smoke.yaml
    python scripts/02_train.py --config configs/resnet18_scratch.yaml
    python scripts/02_train.py --config configs/mobilenet_v2_scratch.yaml
    python scripts/02_train.py --config configs/base.yaml --set training.epochs=5
    python scripts/02_train.py --config configs/resnet18_scratch.yaml \
        --resume outputs/runs/resnet18_scratch_20261129-1430/last.pth

Tham số:
    --config    BẮT BUỘC
    --set       ghi đè config, dạng key.path=value, lặp được nhiều lần
    --resume    đường dẫn last.pth, train tiếp khi Colab ngắt giữa run

LƯU Ý: chạy smoke.yaml trước mỗi run thật. Bỏ bước đó rồi chạy 25 phút và hỏng
ở phút thứ 24 là chuyện đã xảy ra với rất nhiều nhóm.

Sinh ra outputs/runs/<run_id>/ gồm config.yaml, best.pth, last.pth,
history.csv, model_summary.txt, class_names.json, train.log.
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from asl.config import load_config
from asl.engine.trainer import fit


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet18 and save checkpoints/history")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    overrides = {}
    for option in args.set:
        key, separator, value = option.partition("=")
        if not separator or not key:
            parser.error("--set requires KEY=VALUE")
        overrides[key] = value
    cfg = load_config(args.config, overrides)
    print(fit(cfg, resume=args.resume))


if __name__ == "__main__":
    main()
