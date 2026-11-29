"""Thu ảnh ký hiệu từ webcam cho phần tự thu thập dữ liệu.

CLI mỏng: chỉ parse args, load config, gọi asl.data.capture_webcam.
Spec: docs/specs/01-data-pipeline.md mục 4

Ví dụ:
    python scripts/00_capture_data.py --member <ten>
    python scripts/00_capture_data.py --member <ten> --target-per-class 50
    python scripts/00_capture_data.py --member <ten> --import-dir D:/anh_dien_thoai

Tham số:
    --config            mặc định configs/base.yaml
    --member            BẮT BUỘC, tên thành viên, dùng trong tên file
    --target-per-class  mặc định 30
    --camera            index webcam, mặc định 0
    --import-dir        nạp từ folder ảnh thay vì dùng webcam
"""

import _bootstrap  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
