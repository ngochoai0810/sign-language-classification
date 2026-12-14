"""Giao diện demo Gradio - TUỲ CHỌN, chỉ làm nếu còn thời gian.

Đây là phần "nếu có thời gian" trong tài liệu, không phải yêu cầu bắt buộc.
Phần demo bắt buộc là notebooks/03_deploy_demo.ipynb.

Spec: docs/specs/05-deployment.md mục 6
"""

from __future__ import annotations

from asl.inference.predict import list_images, load_model_for_inference, predict_image
from asl.config import project_root, setup_logging
import sys
import argparse
from pathlib import Path


def build_app(ckpt_path: Path):
    """Interface Gradio: upload hoặc webcam -> top-3 kèm xác suất.

    - Input: gr.Image(type="filepath"), cho phép upload hoặc dùng webcam
    - Output: gr.Label(num_top_classes=3), Gradio tự vẽ bar chart xác suất
    - gr.Examples trỏ vào data/demo/ để người xem click thử ngay
    """
    import gradio as gr

    model, class_names, img_size = load_model_for_inference(ckpt_path)

    def predict(image_path):
        if image_path is None:
            return None
        result = predict_image(model, image_path, class_names, img_size,
                               model.info["device"])
        return dict(result["topk"])

    demo_dir = project_root() / "data" / "demo"
    examples = [str(p) for p in list_images(demo_dir)]
    with gr.Blocks(title="Nhận diện chữ cái ASL") as app:
        gr.Markdown(f"# Nhận diện chữ cái ASL\nMô hình: `{model.info['run_id']}`, "
                    f"epoch {model.info['epoch']}, val_acc {model.info['val_acc']:.3f}")
        with gr.Row():
            image = gr.Image(type="filepath", format="png", label="Ảnh bàn tay")
            label = gr.Label(num_top_classes=3, label="Dự đoán")
        image.change(predict, image, label)
        if examples:
            gr.Examples(examples, inputs=image)
    return app


def main() -> None:
    """CLI: python -m asl.inference.app_gradio --ckpt <path>.

    demo.launch(share=True) nếu chạy trên Colab.
    """
    parser = argparse.ArgumentParser(description="Demo Gradio")
    parser.add_argument("--ckpt", required=True, type=Path, help="đường dẫn best.pth")
    args = parser.parse_args()
    setup_logging()
    build_app(args.ckpt).launch(share="google.colab" in sys.modules)


if __name__ == "__main__":
    main()
