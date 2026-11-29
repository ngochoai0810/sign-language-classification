"""ResNet-18 từ torchvision với trọng số pretrain ImageNet.

Spec: docs/specs/02-models.md mục 2
"""

from __future__ import annotations

from torch import nn


def build_pretrained_resnet18(num_classes: int,
                              freeze_backbone: bool = False) -> nn.Module:
    """resnet18(IMAGENET1K_V1) với lớp fc thay thành Linear(512, num_classes).

    Các bước:
        1. model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        2. in_features = model.fc.in_features  (bằng 512)
        3. model.fc = nn.Linear(in_features, num_classes)
        4. nếu freeze_backbone: requires_grad_(False) cho mọi tham số trừ fc

    Mặc định KHÔNG freeze, để so sánh đúng nghĩa "cùng dữ liệu, cùng số epoch".
    Freeze thì nhánh này chỉ train một lớp Linear, và chênh lệch thời gian train
    sẽ phản ánh việc freeze chứ không phải việc pretrain. Fine-tune toàn bộ với
    lr = 1e-4 (nhỏ hơn 10x nhánh scratch) giữ cho trọng số ImageNet không bị
    phá ngay epoch đầu.

    freeze_backbone vẫn để trong API vì nó là một thí nghiệm phụ hay, nếu nhóm
    còn thời gian: so sánh feature extraction vs full fine-tuning.

    LƯU Ý: trọng số pretrain được học trên ảnh normalize bằng ImageNet mean/std.
    Dùng mean/std khác thì phần lớn lợi ích của pretrain mất đi - vì vậy
    cfg.data.normalize đặt đúng hai giá trị đó cho CẢ HAI nhánh.
    """
    raise NotImplementedError
