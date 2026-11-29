"""Train một mô hình theo config.

CLI mỏng: chỉ parse args, set_seed, load config, gọi asl.engine.trainer.fit.
Spec: docs/specs/03-training.md

Ví dụ:
    python scripts/02_train.py --config configs/smoke.yaml
    python scripts/02_train.py --config configs/resnet18_scratch.yaml
    python scripts/02_train.py --config configs/resnet18_pretrained.yaml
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


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
