"""Chọn mô hình theo config, đếm tham số, in bảng layer.

Spec: docs/specs/02-models.md mục 3
"""

from __future__ import annotations

from torch import nn

from asl.config import Config


def build_model(cfg: Config, *, load_weights: bool = True) -> nn.Module:
    """Dựng mô hình theo cfg.model.

        name="resnet18", pretrained=false -> ResNet18(num_classes) tự viết
        name="resnet18", pretrained=true  -> build_pretrained_resnet18(...)

    num_classes = len(cfg.data.classes).

    Raises:
        ValueError: Tên mô hình không hợp lệ, kèm danh sách tên hợp lệ.
    """
    if cfg.model.name == "mobilenet_v2":
        if cfg.model.pretrained:
            raise ValueError("MobileNetV2 chỉ hỗ trợ khởi tạo từ đầu")
        from asl.models.mobilenet_v2 import MobileNetV2

        return MobileNetV2(len(cfg.data.classes))
    if cfg.model.name != "resnet18":
        raise ValueError(f"Unknown model {cfg.model.name!r}; supported: resnet18, mobilenet_v2")
    if cfg.model.pretrained:
        from asl.models.pretrained import build_pretrained_resnet18

        return build_pretrained_resnet18(
            len(cfg.data.classes), cfg.model.freeze_backbone, load_weights=load_weights,
        )
    from asl.models.resnet18_scratch import ResNet18

    return ResNet18(len(cfg.data.classes))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Trả về (tổng số tham số, số tham số trainable)."""
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def summarize(model: nn.Module, img_size: int) -> str:
    """Bảng layer + tham số, tương đương model.summary() của Keras.

    Dùng torchinfo.summary(model, input_size=(1, 3, img_size, img_size)) nếu
    có; ngược lại tự in tên lớp, output shape, số tham số, và tổng ở cuối.

    Kết quả được ghi vào outputs/runs/<run_id>/model_summary.txt - dán vào
    báo cáo.
    """
    from torchinfo import summary

    return str(summary(model, input_size=(1, 3, img_size, img_size),
                       device=next(model.parameters()).device, mode="eval", verbose=0))
