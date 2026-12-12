"""Thu ảnh ký hiệu từ webcam cho phần tự thu thập dữ liệu.

CLI mỏng: chỉ parse args, load config, gọi asl.data.capture_webcam.
Spec: docs/specs/01-data-pipeline.md mục 4

Ví dụ:
    python scripts/00_capture_data.py --member <ten>
    python scripts/00_capture_data.py --member <ten> --target-per-class 50
    python scripts/00_capture_data.py --member <ten> --import-dir D:/anh_dien_thoai
    python scripts/00_capture_data.py --selftest
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from asl.config import load_config, set_seed, setup_logging
from asl.data.capture_webcam import capture, import_from_dir, selftest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--member",
                   help="tên thành viên, dùng trong tên file ảnh "
                        "(bắt buộc, trừ khi dùng --selftest)")
    p.add_argument("--target-per-class", type=int, default=30)
    p.add_argument("--camera", type=int, default=0, help="index webcam")
    p.add_argument("--burst-count", type=int, default=10,
                   help="số ảnh mỗi lần bấm c")
    p.add_argument("--burst-delay", type=float, default=0.3,
                   help="giãn cách giữa các ảnh trong một loạt, tính bằng giây")
    p.add_argument("--import-dir",
                   help="nạp từ thư mục <dir>/<A..Z>/*.jpg thay vì dùng webcam")
    p.add_argument("--selftest", action="store_true",
                   help="kiểm camera, overlay và ghi file rồi thoát, không mở cửa sổ")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_config(args.config)
    set_seed(cfg.project.seed)

    if args.selftest:
        raise SystemExit(0 if selftest(cfg, camera=args.camera) else 1)

    if not args.member:
        raise SystemExit("thiếu --member: cần tên thành viên để đặt tên file ảnh")

    if args.import_dir:
        import_from_dir(cfg, args.import_dir, args.member)
    else:
        capture(cfg, args.member,
                target_per_class=args.target_per_class,
                camera=args.camera,
                burst_count=args.burst_count,
                burst_delay=args.burst_delay)


if __name__ == "__main__":
    main()
