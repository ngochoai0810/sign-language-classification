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

import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

from asl.config import setup_logging
from asl.inference.predict import load_model_for_inference, predict_batch

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", type=Path, required=True, help="đường dẫn best.pth")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=Path, help="một ảnh")
    g.add_argument("--dir", type=Path, help="cả folder ảnh")
    p.add_argument("--topk", type=int, default=3, help="mặc định 3")
    p.add_argument("--device", default=None, help="cuda hoặc cpu, mặc định tự chọn")
    args = p.parse_args()

    if args.image:
        paths = [args.image]
    else:
        if not args.dir.is_dir():
            p.error(f"không có folder {args.dir}")
        paths = sorted(f for f in args.dir.iterdir() if f.suffix.lower() in IMG_EXT)
        if not paths:
            p.error(f"folder {args.dir} không có ảnh nào ({sorted(IMG_EXT)})")

    setup_logging(None)
    model, class_names, img_size = load_model_for_inference(args.ckpt, args.device)
    info = model.asl_info
    va = info["val_acc"]
    print(f"Checkpoint: {info['run_id']}  (epoch {info['epoch']}, "
          f"val_acc {va:.3f})" if isinstance(va, float) else
          f"Checkpoint: {info['run_id']}  (epoch {info['epoch']})")
    print(f"Device: {info['device']}\n")

    results = predict_batch(model, paths, class_names, img_size, info["device"],
                            topk=args.topk)
    w = max(len("ảnh"), *(len(r["path"].name) for r in results)) + 2
    print(f"{'ảnh':<{w}}{'dự đoán':<10}{'độ tin cậy':<13}top-{args.topk}")
    print("-" * (w + 60))
    for r in results:
        name = r["path"].name
        if "error" in r:
            print(f"{name:<{w}}LỖI: {r['error']}")
            continue
        top = " | ".join(f"{c} {p_:.3f}" for c, p_ in r["topk"])
        print(f"{name:<{w}}{r['class']:<10}{r['confidence']:<13.3f}{top}")
    # Dòng gọn đúng như tiêu chí hoàn thành của spec khi chỉ có một ảnh
    if args.image and "error" not in results[0]:
        print(f"\n{results[0]['class']}  ({results[0]['confidence']:.3f})")


if __name__ == "__main__":
    main()
