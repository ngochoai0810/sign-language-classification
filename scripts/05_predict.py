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


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
