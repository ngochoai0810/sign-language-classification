"""MobileNetV2 tự viết theo sơ đồ ASL 224 × 224, với 26 lớp mặc định."""

from torch import Tensor, nn


def conv_bn_relu6(in_channels: int, out_channels: int, kernel_size: int,
                  stride: int = 1, groups: int = 1) -> nn.Sequential:
    """Ghép convolution, batch normalization và ReLU6 cho các lớp phi tuyến."""
    return nn.Sequential(
        # Padding giữ nguyên chiều không gian với stride 1.
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                  padding=kernel_size // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    """Mở rộng kênh, lọc depthwise, chiếu tuyến tính về ít kênh hơn."""

    def __init__(self, in_channels: int, out_channels: int,
                 expansion: int, stride: int) -> None:
        super().__init__()
        expanded_channels = in_channels * expansion
        self.use_skip = stride == 1 and in_channels == out_channels

        # Khối đầu có t = 1 nên đi thẳng vào depthwise convolution.
        self.expand = (conv_bn_relu6(in_channels, expanded_channels, 1)
                       if expansion != 1 else nn.Identity())
        # Mỗi nhóm nhận đúng một kênh, tức một bộ lọc 3 × 3 cho mỗi kênh.
        self.depthwise = conv_bn_relu6(expanded_channels, expanded_channels, 3,
                                       stride=stride, groups=expanded_channels)
        # Giữ phép chiếu tuyến tính bằng cách kết thúc ở BatchNorm.
        self.project = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        expanded = self.expand(x)
        filtered = self.depthwise(expanded)
        projected = self.project(filtered)
        # Chỉ cộng đầu vào khi hai tensor cùng kích thước và số kênh.
        return x + projected if self.use_skip else projected


class MobileNetV2(nn.Module):
    """17 bottleneck, global average pooling, Dropout 0.2 và đầu phân loại."""

    # Mỗi hàng gồm t, số kênh ra, số block và stride của block đầu tiên.
    STAGES = (
        (1, 16, 1, 1),    # 112 × 112
        (6, 24, 2, 2),    # 56 × 56
        (6, 32, 3, 2),    # 28 × 28
        (6, 64, 4, 2),    # 14 × 14
        (6, 96, 3, 1),    # 14 × 14
        (6, 160, 3, 2),   # 7 × 7
        (6, 320, 1, 1),   # 7 × 7
    )

    def __init__(self, num_classes: int = 26) -> None:
        super().__init__()
        self.stem = conv_bn_relu6(3, 32, 3, stride=2)
        in_channels = 32
        self.stages = nn.ModuleList()
        for expansion, out_channels, repeats, first_stride in self.STAGES:
            blocks = []
            for index in range(repeats):
                stride = first_stride if index == 0 else 1
                blocks.append(InvertedResidual(in_channels, out_channels, expansion, stride))
                in_channels = out_channels
            self.stages.append(nn.Sequential(*blocks))

        self.head = conv_bn_relu6(in_channels, 1280, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(1280, num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Khởi tạo convolution bằng Kaiming và đầu Linear với phân phối chuẩn."""
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0, std=0.01)
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.head(x)
        # Pooling thu mỗi feature map về một số, rồi flatten thành (N, 1280).
        x = self.pool(x).flatten(1)
        # CrossEntropyLoss nhận logits trực tiếp. Softmax được áp dụng khi demo.
        return self.classifier(self.dropout(x))
