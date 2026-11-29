"""Giao diện demo Gradio - TUỲ CHỌN, chỉ làm nếu còn thời gian.

Đây là phần "nếu có thời gian" trong tài liệu, không phải yêu cầu bắt buộc.
Phần demo bắt buộc là notebooks/03_deploy_demo.ipynb.

Spec: docs/specs/05-deployment.md mục 6
"""

from __future__ import annotations

from pathlib import Path


def build_app(ckpt_path: Path):
    """Interface Gradio: upload hoặc webcam -> top-3 kèm xác suất.

    - Input: gr.Image(type="filepath"), cho phép upload hoặc dùng webcam
    - Output: gr.Label(num_top_classes=3), Gradio tự vẽ bar chart xác suất
    - gr.Examples trỏ vào data/demo/ để người xem click thử ngay
    """
    raise NotImplementedError


def main() -> None:
    """CLI: python -m asl.inference.app_gradio --ckpt <path>.

    demo.launch(share=True) nếu chạy trên Colab.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
