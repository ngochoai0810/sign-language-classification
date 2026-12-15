"""Lưu và nạp checkpoint, chỉ ghi best.pth khi val_accuracy cải thiện.

Spec: docs/specs/03-training.md mục 5
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import logging
import math
import torch
from torch import nn

from asl.config import Config


def save_checkpoint(path: Path, model: nn.Module, optimizer,
                    epoch: int, val_acc: float, cfg: Config,
                    class_names: list[str], **training_state: Any) -> None:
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
    def plain(value):
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value

    payload = dict(state_dict=model.state_dict(),
                   epoch=epoch, val_acc=val_acc, class_names=class_names,
                   img_size=cfg.data.img_size, cfg=plain(cfg.to_dict()),
                   model_name=cfg.model.name, pretrained=cfg.model.pretrained,
                   **training_state)
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    write_checkpoint(path, payload)


def weights_payload(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Giữ trọng số và thông tin dựng mô hình để suy luận."""
    keys = ('state_dict', 'epoch', 'val_acc', 'class_names', 'img_size',
            'cfg', 'model_name', 'pretrained')
    return {key: checkpoint[key] for key in keys}


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Chỉ thay checkpoint cũ sau khi ghi xong tập tin mới."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    """Nạp checkpoint và log run_id, epoch, val_acc của nó."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    logging.getLogger(__name__).info("Loaded %s: epoch=%d val_acc=%.4f",
                                     path, checkpoint["epoch"], checkpoint["val_acc"])
    return checkpoint


def is_improvement(current: float, best: float, mode: str,
                   min_delta: float = 0.0) -> bool:
    """mode max cho accuracy, mode min cho loss."""
    if mode not in {"min", "max"}:
        raise ValueError("mode must be min or max")
    if not math.isfinite(current):
        return False
    return current > best + min_delta if mode == "max" else current < best - min_delta
