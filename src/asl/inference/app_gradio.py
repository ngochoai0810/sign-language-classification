"""Giao diện demo Gradio - TUỲ CHỌN, chỉ làm nếu còn thời gian.

Đây là phần "nếu có thời gian" trong tài liệu, không phải yêu cầu bắt buộc.
Phần demo bắt buộc là notebooks/03_deploy_demo.ipynb.

Spec: docs/specs/05-deployment.md mục 6
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from asl.inference.predict import load_model_for_inference, predict_image

logger = logging.getLogger(__name__)

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def build_app(ckpt_path: Path, examples_dir: Path | None = None,
              device: str | None = None):
    """Interface Gradio: upload hoặc webcam -> top-3 kèm xác suất.

    - Input: gr.Image(type="filepath"), cho phép upload hoặc dùng webcam
    - Output: gr.Label(num_top_classes=3), Gradio tự vẽ bar chart xác suất
    - gr.Examples trỏ vào data/demo/ để người xem click thử ngay

    Mô hình chỉ nạp MỘT lần ở đây, không nạp lại mỗi lần bấm.
    """
    import gradio as gr  # import muộn: gradio là phụ thuộc tuỳ chọn

    model, class_names, img_size = load_model_for_inference(ckpt_path, device)
    dev = model.asl_info["device"]
    info = model.asl_info

    def classify(image_path: str | None) -> dict[str, float]:
        if not image_path:
            raise gr.Error("Hãy tải ảnh lên hoặc chụp từ webcam trước.")
        res = predict_image(model, Path(image_path), class_names, img_size,
                            dev, topk=3)
        return {name: p for name, p in res["topk"]}

    val_acc = info["val_acc"]
    desc = (f"Mô hình: {info['run_id']} · epoch {info['epoch']}"
            + (f" · val_acc {val_acc:.4f}" if isinstance(val_acc, float) else ""))
    with gr.Blocks(title="Nhận dạng chữ cái ASL") as demo:
        gr.Markdown(f"# Nhận dạng chữ cái ngôn ngữ ký hiệu (ASL)\n{desc}")
        with gr.Row():
            inp = gr.Image(type="filepath", sources=["upload", "webcam"],
                           label="Ảnh bàn tay")
            out = gr.Label(num_top_classes=3, label="Dự đoán (top-3)")
        gr.Button("Dự đoán", variant="primary").click(classify, inp, out)
        inp.change(classify, inp, out)
        if examples_dir is not None and Path(examples_dir).is_dir():
            files = sorted(str(p) for p in Path(examples_dir).iterdir()
                           if p.suffix.lower() in _IMG_EXT)
            if files:
                gr.Examples(examples=files, inputs=inp, outputs=out,
                            fn=classify, run_on_click=True, examples_per_page=26)
    return demo


def main() -> None:
    """CLI: python -m asl.inference.app_gradio --ckpt <path>.

    demo.launch(share=True) nếu chạy trên Colab.
    """
    p = argparse.ArgumentParser(description="Demo Gradio nhận dạng chữ cái ASL")
    p.add_argument("--ckpt", type=Path, required=True, help="đường dẫn best.pth")
    p.add_argument("--examples", type=Path, default=Path("data/demo"),
                   help="folder ảnh mẫu để click thử (mặc định data/demo)")
    p.add_argument("--device", default=None, help="cuda hoặc cpu, mặc định tự chọn")
    p.add_argument("--share", action="store_true",
                   help="tạo link công khai (dùng trên Colab)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    build_app(args.ckpt, args.examples, args.device).launch(share=args.share)


if __name__ == "__main__":
    main()
