# 02 — Mô hình

**Mục tiêu.** Hai mô hình cùng kiến trúc ResNet-18, chỉ khác trọng số khởi tạo:
một nhánh **tự viết, random init**, một nhánh **torchvision, pretrain ImageNet**.

**Input.** Tensor `(B, 3, img_size, img_size)` đã normalize theo ImageNet
mean/std. **Output.** Logit `(B, 26)` — chưa qua softmax, vì `CrossEntropyLoss`
tự làm việc đó.

**Ràng buộc.**
- Nhánh scratch **không được import `torchvision.models`**. Đây là yêu cầu của
  đề bài, và cũng là phần thầy sẽ hỏi kỹ nhất.
- Hai nhánh phải nhận cùng kích thước input và trả cùng shape output, để dùng
  chung training loop và chung bộ đánh giá.

**Tiêu chí hoàn thành.** `tests/test_model_shapes.py` pass; số tham số của nhánh
scratch nằm trong khoảng 11,1–11,3 triệu; hai nhánh chạy được qua
`02_train.py` với `smoke.yaml`.

---

## 1. Nhánh scratch — `resnet18_scratch.py`

### Vì sao ResNet có skip connection

Mạng càng sâu thì gradient truyền ngược càng bị suy giảm, và nghịch lý là mạng
34 lớp *thường* lại kém hơn mạng 18 lớp nếu xếp conv thuần. ResNet giải quyết
bằng cách cho mỗi khối học **phần dư** (residual) thay vì học cả hàm:

```
          x ───────────────────────────┐  (skip connection / identity)
          │                            │
          ▼                            │
    conv 3×3 → BN → ReLU               │
          │                            │
          ▼                            │
    conv 3×3 → BN                      │
          │                            │
          ▼                            ▼
          └────────────  +  ───────────┘
                         │
                         ▼
                       ReLU
```

Khối học `F(x)`, đầu ra là `F(x) + x`. Nếu khối không có gì hữu ích để học thì
chỉ cần đẩy `F(x) → 0`, và tín hiệu `x` vẫn đi qua nguyên vẹn. Gradient cũng
chảy thẳng qua nhánh skip, nên mạng sâu vẫn train được.

### `BasicBlock`

```python
class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Thành phần:

| Thứ tự | Lớp |
|---|---|
| 1 | `Conv2d(in, out, kernel_size=3, stride=stride, padding=1, bias=False)` |
| 2 | `BatchNorm2d(out)` |
| 3 | `ReLU(inplace=True)` |
| 4 | `Conv2d(out, out, kernel_size=3, stride=1, padding=1, bias=False)` |
| 5 | `BatchNorm2d(out)` |
| 6 | `+ downsample(x)` nếu có, ngược lại `+ x` |
| 7 | `ReLU(inplace=True)` |

`downsample` chỉ xuất hiện khi `stride != 1` **hoặc** `in_channels != out_channels`,
và là `Sequential(Conv2d(in, out, kernel_size=1, stride=stride, bias=False),
BatchNorm2d(out))`. Không có nó thì phép `+` lỗi vì hai tensor khác shape.

`bias=False` ở mọi conv vì ngay sau đó là BatchNorm — BN đã có tham số dịch
riêng, thêm bias là dư và chỉ làm chậm.

### `ResNet18`

```python
class ResNet18(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 3) -> None: ...
    def _make_layer(self, out_channels: int, blocks: int,
                    stride: int) -> nn.Sequential: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Cấu trúc, với input `(B, 3, 224, 224)`:

| Stage | Lớp | Output shape |
|---|---|---|
| stem | `Conv2d(3, 64, k=7, s=2, p=3, bias=False)` → `BN` → `ReLU` | `(B, 64, 112, 112)` |
| | `MaxPool2d(k=3, s=2, p=1)` | `(B, 64, 56, 56)` |
| layer1 | 2 × `BasicBlock(64, 64, stride=1)` | `(B, 64, 56, 56)` |
| layer2 | 2 × `BasicBlock(64→128, stride=2)` | `(B, 128, 28, 28)` |
| layer3 | 2 × `BasicBlock(128→256, stride=2)` | `(B, 256, 14, 14)` |
| layer4 | 2 × `BasicBlock(256→512, stride=2)` | `(B, 512, 7, 7)` |
| head | `AdaptiveAvgPool2d((1, 1))` | `(B, 512, 1, 1)` |
| | `Flatten` → `Linear(512, num_classes)` | `(B, 26)` |

Cấu hình `[2, 2, 2, 2]` block và `[64, 128, 256, 512]` channel chính là định
nghĩa của ResNet-18. Trong mỗi stage, **chỉ block đầu** có `stride=2`; block
thứ hai luôn `stride=1`.

`AdaptiveAvgPool2d` thay vì `Flatten` trực tiếp để mạng chấp nhận được nhiều
kích thước input khác nhau — cần thiết vì `smoke.yaml` dùng ảnh 96×96 trong khi
`base.yaml` dùng 224×224.

### Khởi tạo trọng số

**Đây là điểm phân biệt với nhánh pretrain, phải làm đúng và phải giải thích
được.**

| Loại lớp | Khởi tạo |
|---|---|
| `Conv2d` | `kaiming_normal_(w, mode='fan_out', nonlinearity='relu')` |
| `BatchNorm2d` | `weight = 1`, `bias = 0` |
| `Linear` | `normal_(w, 0, 0.01)`, `bias = 0` |

Kaiming (còn gọi He initialization) đặt phương sai trọng số theo số kết nối, để
phương sai tín hiệu không phình ra hay teo đi khi đi qua nhiều lớp ReLU. Dùng
`normal_(0, 1)` thường thì mạng 18 lớp không hội tụ.

**Không nạp bất kỳ trọng số pretrain nào vào nhánh này.**

### Số tham số

Khoảng **11,2 triệu** với `num_classes=26`. Nếu con số lệch nhiều thì sai cấu
trúc — kiểm lại số block mỗi stage và số channel.

## 2. Nhánh pretrain — `pretrained.py`

```python
def build_pretrained_resnet18(num_classes: int,
                              freeze_backbone: bool = False) -> nn.Module
```

Các bước:

1. `model = torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`
2. `in_features = model.fc.in_features` (bằng 512)
3. `model.fc = nn.Linear(in_features, num_classes)` — lớp cuối ImageNet có
   1000 output, phải thay bằng 26.
4. Nếu `freeze_backbone=True` thì `requires_grad_(False)` cho mọi tham số trừ
   `fc`. **Mặc định là `False`.**

### Vì sao fine-tune toàn bộ, không freeze

Để so sánh đúng nghĩa "cùng số epoch, cùng dữ liệu". Nếu freeze backbone thì
nhánh pretrain chỉ train một lớp Linear, và chênh lệch thời gian train sẽ phản
ánh việc freeze chứ không phải việc pretrain. Fine-tune toàn bộ với
`lr = 1e-4` (nhỏ hơn 10× so với nhánh scratch) giữ cho trọng số ImageNet không
bị phá ngay epoch đầu.

`freeze_backbone` vẫn để trong API vì nó là một thí nghiệm phụ hay, nếu nhóm
còn thời gian: so sánh feature extraction vs full fine-tuning.

### Ảnh phải chuẩn hoá theo ImageNet

Trọng số pretrain được học trên ảnh normalize bằng
`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`. Dùng mean/std khác
(hoặc không normalize) thì phần lớn lợi ích của pretrain mất đi. Vì vậy
[`01-data-pipeline.md`](01-data-pipeline.md) mục 8 đặt đúng hai con số này cho
**cả hai** nhánh — cũng để điều kiện so sánh giống nhau.

## 3. `registry.py` — chọn mô hình

```python
def build_model(cfg: Config) -> nn.Module
def count_parameters(model: nn.Module) -> tuple[int, int]
    """Trả về (tổng số tham số, số tham số trainable)."""
def summarize(model: nn.Module, img_size: int) -> str
    """Bảng layer + tham số, tương đương model.summary() của Keras."""
```

`build_model` đọc `cfg.model`:

| `cfg.model.name` | `cfg.model.pretrained` | Kết quả |
|---|---|---|
| `resnet18` | `false` | `ResNet18(num_classes)` tự viết |
| `resnet18` | `true` | `build_pretrained_resnet18(num_classes)` |

Tên khác thì raise `ValueError` với danh sách tên hợp lệ. Thêm mô hình mới (ví
dụ MobileNetV2 tự viết) chỉ cần thêm một nhánh ở đây — nhưng đó là việc ngoài
phạm vi, xem [`09-open-decisions.md`](09-open-decisions.md).

`summarize` dùng `torchinfo.summary(model, input_size=(1, 3, img_size, img_size))`
nếu có, ngược lại tự in: tên lớp, output shape, số tham số, và tổng ở cuối. Kết
quả được ghi vào `outputs/runs/<run_id>/model_summary.txt` — dán vào báo cáo.

## Câu hỏi vấn đáp liên quan

| Câu hỏi | Lấy câu trả lời ở đâu |
|---|---|
| Giải thích kiến trúc ResNet, khối residual, skip connection | Mục 1, phần "Vì sao ResNet có skip connection" |
| Vì sao cần `downsample` trong `BasicBlock`? | Mục 1, `BasicBlock` |
| Vì sao `bias=False` ở conv? | Mục 1, `BasicBlock` |
| Số tham số của mỗi mô hình? | `outputs/runs/<run_id>/model_summary.txt` |
| Nhóm đã sửa gì so với code gốc trong GitHub của thầy? | Cần link repo của thầy trước — [09](09-open-decisions.md) mục 1 |
| Khác nhau giữa train từ đầu và dùng pretrain? | Mục 2, phần "Vì sao fine-tune toàn bộ" + bảng so sánh ở [04](04-evaluation.md) |
| Kaiming init là gì, vì sao cần? | Mục 1, "Khởi tạo trọng số" |
