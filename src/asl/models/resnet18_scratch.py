"""ResNet-18 TỰ VIẾT từ đầu bằng nn.Module, khởi tạo trọng số ngẫu nhiên.

KHÔNG ĐƯỢC import torchvision.models trong file này. Đây là yêu cầu của đề bài
và là phần thầy sẽ hỏi kỹ nhất.

Spec: docs/specs/02-models.md mục 1
"""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    """Khối residual của ResNet-18: đầu ra là F(x) + x.

    Thành phần theo thứ tự:
        conv3x3(stride) -> BN -> ReLU -> conv3x3 -> BN -> (+ skip) -> ReLU

    Nếu khối không có gì hữu ích để học, nó chỉ cần đẩy F(x) -> 0 và tín hiệu x
    đi qua nguyên vẹn. Gradient cũng chảy thẳng qua nhánh skip về các lớp đầu,
    nên mạng sâu vẫn train được.

    downsample chỉ xuất hiện khi stride != 1 HOẶC in_channels != out_channels,
    và là Sequential(Conv2d(k=1, stride=stride, bias=False), BatchNorm2d).
    Không có nó thì phép + lỗi vì hai tensor khác shape.

    bias=False ở mọi conv vì ngay sau đó là BatchNorm - BN đã có tham số dịch
    riêng, thêm bias là dư và chỉ làm chậm.
    """

    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18(nn.Module):
    """ResNet-18: stem + 4 stage [2,2,2,2] block, channel [64,128,256,512].

    Với input (B, 3, 224, 224):
        stem   conv7x7/s2 -> BN -> ReLU         (B, 64, 112, 112)
               maxpool 3x3/s2                   (B, 64, 56, 56)
        layer1 2 x BasicBlock(64, 64, s=1)      (B, 64, 56, 56)
        layer2 2 x BasicBlock(64->128, s=2)     (B, 128, 28, 28)
        layer3 2 x BasicBlock(128->256, s=2)    (B, 256, 14, 14)
        layer4 2 x BasicBlock(256->512, s=2)    (B, 512, 7, 7)
        head   AdaptiveAvgPool2d((1,1))         (B, 512, 1, 1)
               Flatten -> Linear(512, 26)       (B, 26)

    Trong mỗi stage, CHỈ block đầu có stride=2; block thứ hai luôn stride=1.

    AdaptiveAvgPool2d thay vì Flatten trực tiếp để mạng chấp nhận nhiều kích
    thước input - cần thiết vì smoke.yaml dùng 96x96 còn base.yaml dùng 224x224.

    Trả về LOGIT, chưa qua softmax (CrossEntropyLoss tự làm việc đó).
    Số tham số với num_classes=26: khoảng 11,2 triệu.
    """

    def __init__(self, num_classes: int, in_channels: int = 3) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        self._init_weights()

    def _make_layer(self, out_channels: int, blocks: int,
                    stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        layers.extend(BasicBlock(out_channels, out_channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Kaiming normal cho Conv2d, (1, 0) cho BatchNorm, normal(0, 0.01) cho Linear.

        Conv2d:      kaiming_normal_(w, mode="fan_out", nonlinearity="relu")
        BatchNorm2d: weight = 1, bias = 0
        Linear:      normal_(w, 0, 0.01), bias = 0

        Kaiming (He init) đặt phương sai trọng số theo số kết nối, để phương sai
        tín hiệu không phình ra hay teo đi khi đi qua nhiều lớp ReLU. Dùng
        normal_(0, 1) thường thì mạng 18 lớp không hội tụ.

        KHÔNG nạp bất kỳ trọng số pretrain nào vào đây.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))
