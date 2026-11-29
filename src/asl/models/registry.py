"""Chọn mô hình theo config, đếm tham số, in bảng layer.

Spec: docs/specs/02-models.md mục 3
"""

from __future__ import annotations

from torch import nn

from asl.config import Config


def build_model(cfg: Config) -> nn.Module:
    """Dựng mô hình theo cfg.model.

        name="resnet18", pretrained=false -> ResNet18(num_classes) tự viết
        name="resnet18", pretrained=true  -> build_pretrained_resnet18(...)

    num_classes = len(cfg.data.classes).

    Raises:
        ValueError: Tên mô hình không hợp lệ, kèm danh sách tên hợp lệ.
    """
    raise NotImplementedError


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Trả về (tổng số tham số, số tham số trainable)."""
    raise NotImplementedError


def summarize(model: nn.Module, img_size: int) -> str:
    """Bảng layer + tham số, tương đương model.summary() của Keras.

    Dùng torchinfo.summary(model, input_size=(1, 3, img_size, img_size)) nếu
    có; ngược lại tự in tên lớp, output shape, số tham số, và tổng ở cuối.

    Kết quả được ghi vào outputs/runs/<run_id>/model_summary.txt - dán vào
    báo cáo.
    """
    raise NotImplementedError
