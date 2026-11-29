"""Lưu và nạp checkpoint, chỉ ghi best.pth khi val_accuracy cải thiện.

Spec: docs/specs/03-training.md mục 5
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import nn

from asl.config import Config


def save_checkpoint(path: Path, model: nn.Module, optimizer,
                    epoch: int, val_acc: float, cfg: Config,
                    class_names: list[str]) -> None:
    """Ghi checkpoint dạng dict với các khoá:

        state_dict        trọng số mô hình
        optimizer_state   để resume khi Colab ngắt
        epoch             trả lời "mô hình tốt nhất ở epoch mấy"
        val_acc           giá trị đã chọn checkpoint theo
        class_names       QUAN TRỌNG NHẤT - inference đọc từ đây, không hardcode
        img_size          để inference resize đúng
        cfg               toàn bộ config, để tái lập
        model_name        để registry.build_model dựng lại đúng kiến trúc
        pretrained        cùng lý do

    class_names và img_size nằm trong checkpoint là cách duy nhất chắc chắn để
    05_predict.py không bị lệch so với lúc train.
    """
    raise NotImplementedError


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    """Nạp checkpoint và log run_id, epoch, val_acc của nó."""
    raise NotImplementedError


def is_improvement(current: float, best: float, mode: str,
                   min_delta: float = 0.0) -> bool:
    """mode max cho accuracy, mode min cho loss."""
    raise NotImplementedError
