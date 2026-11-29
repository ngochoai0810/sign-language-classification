"""Thu ảnh ký hiệu từ webcam, lưu theo class và theo thành viên.

Phần tự thu thập dữ liệu là điểm được thầy đánh giá cao, nên tool này phải dễ
dùng để cả nhóm thật sự chụp đủ 26 class.

Phím: SPACE chụp 1 | c chụp liên tục | n/p đổi class | q thoát.

Spec: docs/specs/01-data-pipeline.md mục 4
"""

from __future__ import annotations

from pathlib import Path

from asl.config import Config


def next_index(class_dir: Path, member: str) -> int:
    """Số thứ tự tiếp theo cho <member>_<idx>.jpg, để chạy lại không ghi đè."""
    raise NotImplementedError


def draw_overlay(frame, class_name: str, class_pos: int, n_classes: int,
                 captured: int, target: int, member: str):
    """Vẽ overlay hướng dẫn và bộ đếm lên frame webcam."""
    raise NotImplementedError


def capture(cfg: Config, member: str, target_per_class: int = 30,
            camera: int = 0, burst_count: int = 10,
            burst_delay: float = 0.3) -> dict[str, int]:
    """Mở webcam và thu ảnh vào data/raw/self_collected/<class>/.

    In ra hướng dẫn khi khởi động:
      - mỗi thành viên chụp ĐỦ cả 26 class, không chia nhau mỗi người vài chữ
      - trong một burst phải đổi nền, khoảng cách, góc tay, ánh sáng
      - không để tay chạm viền khung hình

    Returns:
        Số ảnh đã chụp mỗi class trong lần chạy này.
    """
    raise NotImplementedError


def import_from_dir(cfg: Config, src_dir: Path, member: str) -> dict[str, int]:
    """Nạp ảnh chụp bằng điện thoại thay cho webcam.

    Đọc mọi ảnh trong src_dir, hỏi class cho từng ảnh, resize, lưu theo đúng
    quy ước <member>_<idx>.jpg.
    """
    raise NotImplementedError
