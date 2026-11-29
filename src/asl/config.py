"""Nạp, merge, validate config YAML và seed hoá mọi nguồn random.

Spec: docs/specs/06-config-schema.md, docs/specs/07-conventions.md mục 4
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """Config sai hoặc thiếu key.

    Thông báo phải nói rõ: key nào, giá trị gì, kỳ vọng gì, sửa ở file nào.
    Xem ví dụ ở cuối docs/specs/06-config-schema.md.
    """


@dataclass
class Config:
    """Config đã merge, truy cập bằng dấu chấm: cfg.data.img_size.

    Mọi path trong đây đã được resolve thành tuyệt đối.
    """

    raw: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        raise NotImplementedError


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> Config:
    """Nạp YAML, resolve `extends`, deep merge, validate, resolve path.

    Args:
        path: File config, ví dụ configs/resnet18_scratch.yaml.
        overrides: Ghi đè từ dòng lệnh, dạng {"training.epochs": 5}.

    Returns:
        Config đã sẵn sàng dùng.

    Raises:
        ConfigError: Khi thiếu key, sai kiểu, hoặc vi phạm ràng buộc.
    """
    raise NotImplementedError


def validate(cfg: Config) -> None:
    """Kiểm mọi ràng buộc trong docs/specs/06-config-schema.md.

    Những kiểm tra bắt buộc:
      - data.split tổng bằng 1.0 (sai số 1e-6)
      - data.classes có 26 phần tử, không trùng, chữ in hoa
      - training.checkpoint.mode khớp monitor (val_accuracy -> max)
      - data.augment KHÔNG có key vertical_flip (raise, kèm giải thích)
      - mọi p trong augment nằm trong [0.0, 1.0]
      - paths.raw_public và paths.raw_self tồn tại
      - prefix của các source đôi một khác nhau
      - cảnh báo nếu freeze_backbone=true mà pretrained=false
    """
    raise NotImplementedError


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed random, numpy, torch, torch.cuda; bật cuDNN deterministic.

    Gọi ở ĐẦU mọi script, trước khi tạo bất cứ gì.
    """
    raise NotImplementedError


def dump_config(cfg: Config, path: Path) -> None:
    """Ghi config đã merge ra YAML, để copy vào outputs/runs/<run_id>/."""
    raise NotImplementedError


def setup_logging(log_file: Path | None = None) -> None:
    """stdout ở mức INFO, file ở mức DEBUG.

    Spec: docs/specs/07-conventions.md mục 5
    """
    raise NotImplementedError


def project_root() -> Path:
    """Gốc dự án, suy ra từ vị trí file này."""
    raise NotImplementedError
