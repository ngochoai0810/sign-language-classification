"""Nạp best.pth và predict ảnh mới. Đây là phần demo trước thầy.

CLI mỏng: gọi asl.inference.predict.
Spec: docs/specs/05-deployment.md

Ví dụ:
    python scripts/05_predict.py --ckpt outputs/runs/<run_id>/best.pth --image data/demo/K.jpg
    python scripts/05_predict.py --ckpt outputs/runs/<run_id>/best.pth --dir data/demo
    python scripts/05_predict.py --ckpt outputs/runs/<run_id>/best.pth --dir data/demo/live --topk 3

Tham số:
    --ckpt      BẮT BUỘC
    --image     một ảnh (loại trừ với --dir)
    --dir       cả folder ảnh (loại trừ với --image)
    --topk      mặc định 3
    --device    cuda hoặc cpu, mặc định tự chọn

In ra bảng: tên file, dự đoán, độ tin cậy, top-3. In cả top-3 chứ không chỉ
top-1, vì độ tin cậy thấp là tín hiệu mô hình đang do dự giữa hai class giống
nhau (ví dụ M và N).
"""

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from asl.config import setup_logging
from asl.inference.predict import list_images, load_model_for_inference, predict_batch


def main() -> None:
    p = argparse.ArgumentParser(description="Predict ảnh mới bằng best.pth")
    p.add_argument("--ckpt", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="một ảnh")
    group.add_argument("--dir", type=Path, help="cả folder ảnh")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--device", choices=["cuda", "cpu"])
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    model, names, size = load_model_for_inference(a.ckpt, a.device)
    paths = [a.image] if a.image else list_images(a.dir)
    if not paths:
        p.error(f"không có ảnh trong {a.dir}")
    print(f"{'ảnh':<20}{'dự đoán':<10}{'tin cậy':<10}top-{a.topk}")
    for r in predict_batch(model, paths, names, size, model.info["device"], a.topk):
        top = " | ".join(f"{c} {v:.3f}" for c, v in r["topk"])
        print(f"{r['path'].name:<20}{r['class']:<10}{r['confidence']:<10.3f}{top}")


if __name__ == "__main__":
    main()
