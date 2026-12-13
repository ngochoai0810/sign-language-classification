# 06 — Schema config

**Mục tiêu.** Mọi tham số của hệ thống nằm trong YAML, không hardcode trong
code. Đổi hành vi = đổi config, không sửa code.

**Cơ chế.** `base.yaml` chứa toàn bộ mặc định. Ba file còn lại chỉ ghi những key
cần **override**, và được merge sâu (deep merge) lên `base.yaml`.

```
base.yaml  ──merge──>  resnet18_scratch.yaml      -> config cuối
base.yaml  ──merge──>  resnet18_pretrained.yaml   -> config cuối
base.yaml  ──merge──>  smoke.yaml                 -> config cuối
```

Mỗi file override khai báo `extends: base.yaml` ở dòng đầu. `config.py` đọc
key này, nạp file cha trước, rồi merge.

---

## `config.py`

```python
@dataclass
class Config:
    """Truy cập bằng dấu chấm: cfg.data.img_size, cfg.training.lr."""

def load_config(path: Path, overrides: dict | None = None) -> Config
    """Nạp YAML, resolve extends, deep merge, validate, resolve path tuyệt đối."""

def validate(cfg: Config) -> None
    """Raise ConfigError với thông báo rõ ràng nếu có key thiếu hoặc sai."""

def set_seed(seed: int, deterministic: bool = True) -> None
    """Seed random, numpy, torch, torch.cuda; bật cuDNN deterministic."""

def dump_config(cfg: Config, path: Path) -> None
    """Ghi config đã merge ra YAML, để copy vào folder run."""
```

`overrides` cho phép `--set training.epochs=5` trên dòng lệnh, tiện khi thử
nhanh mà không muốn tạo file config mới.

Mọi path trong config là **tương đối so với gốc dự án**, và `load_config`
resolve thành tuyệt đối. Code không bao giờ nhận path tương đối.

---

## Khối `project`

| Key | Kiểu | Mặc định | Ý nghĩa | Ràng buộc |
|---|---|---|---|---|
| `project.name` | str | `sign-language-classification` | Tên dự án, dùng trong log | không rỗng |
| `project.seed` | int | `42` | Seed cho mọi nguồn random | ≥ 0 |

## Khối `paths`

| Key | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `paths.raw_public` | str | `D:/asl-data/raw/public` | Gốc 2 bộ công khai |
| `paths.raw_self` | str | `D:/asl-data/raw/self_collected` | Ảnh webcam của nhóm |
| `paths.interim` | str | `D:/asl-data/interim` | Nơi để merged/, các report, manifest |
| `paths.processed` | str | `D:/asl-data/processed` | 3 folder train/val/test |
| `paths.demo` | str | `data/demo` | Ảnh demo cho bước 5 |
| `paths.outputs` | str | `outputs` | Gốc mọi output |

`validate` kiểm `paths.raw_public` và `paths.raw_self` **tồn tại**; các path
output thì tự tạo nếu chưa có.

## Khối `data`

| Key | Kiểu | Mặc định | Ý nghĩa | Ràng buộc |
|---|---|---|---|---|
| `data.classes` | list[str] | `[A … Z]` | Tập nhãn chuẩn | 26 phần tử, không trùng, chữ in hoa |
| `data.img_size` | int | `128` | Cạnh tensor đầu vào của model | 32 ≤ x ≤ 512 |
| `data.pre_resize_size` | int | `144` | Cạnh ảnh lưu sẵn cho bước augment | Số nguyên dương |
| `data.sources` | list[dict] | xem dưới | Các nguồn dữ liệu | ≥ 1 phần tử |
| `data.split.train` | float | `0.70` | Tỉ lệ train | 0 < x < 1 |
| `data.split.val` | float | `0.15` | Tỉ lệ validation | 0 < x < 1 |
| `data.split.test` | float | `0.15` | Tỉ lệ test | 0 < x < 1 |
| `data.clean.min_side` | int | `64` | Bỏ ảnh có cạnh ngắn hơn | > 0 |
| `data.clean.phash_threshold` | int | `3` | Hamming distance coi là trùng | 0 ≤ x ≤ 16 |
| `data.clean.imbalance_warn_factor` | float | `2.0` | Cảnh báo nếu class lệch hơn N lần median | > 1 |
| `data.normalize.mean` | list[float] | `[0.485, 0.456, 0.406]` | ImageNet mean | 3 phần tử |
| `data.normalize.std` | list[float] | `[0.229, 0.224, 0.225]` | ImageNet std | 3 phần tử, > 0 |

`validate` kiểm `split.train + split.val + split.test == 1.0` (sai số 1e-6) và
báo lỗi rõ nếu không.

**Không đổi `normalize.mean/std`** trừ khi hiểu rõ hậu quả — xem
[`02-models.md`](02-models.md) mục 2.

### `data.sources[i]`

| Key | Kiểu | Ý nghĩa | Ràng buộc |
|---|---|---|---|
| `name` | str | Tên nguồn, dùng làm giá trị cột `source` | duy nhất trong list |
| `adapter` | str | Adapter trong `sources.py` | một trong `grassknoted`, `asl_hg`, `american_hand_signs`, `imagefolder` |
| `root` | str | Folder gốc của nguồn | phải tồn tại |
| `prefix` | str | Tiền tố tên file sau ingest | duy nhất, kết thúc bằng `_` |
| `n_per_class` | int hoặc null | Lấy bao nhiêu ảnh mỗi class; `null` = lấy hết | > 0 hoặc null |

### `data.augment`

Chỉ áp cho tập train. Mỗi phép biến đổi là một khối con; đặt `p: 0.0` để tắt
mà không phải sửa code.

| Key | Kiểu | Mặc định |
|---|---|---|
| `augment.rotate.limit` | int | `15` |
| `augment.rotate.p` | float | `0.7` |
| `augment.horizontal_flip.p` | float | `0.0` |
| `augment.brightness_contrast.brightness_limit` | float | `0.25` |
| `augment.brightness_contrast.contrast_limit` | float | `0.25` |
| `augment.brightness_contrast.p` | float | `0.7` |
| `augment.hue_saturation.hue_shift_limit` | int | `10` |
| `augment.hue_saturation.sat_shift_limit` | int | `20` |
| `augment.hue_saturation.val_shift_limit` | int | `15` |
| `augment.hue_saturation.p` | float | `0.0` |
| `augment.shift_scale_rotate.shift_limit` | float | `0.08` |
| `augment.shift_scale_rotate.scale_limit` | float | `0.15` |
| `augment.shift_scale_rotate.rotate_limit` | int | `0` |
| `augment.shift_scale_rotate.p` | float | `0.5` |

Mọi `p` phải nằm trong `[0.0, 1.0]`.

**Không có key `vertical_flip`.** Nó bị loại có chủ ý — xem
[`01-data-pipeline.md`](01-data-pipeline.md) mục 8. `validate` phải **raise lỗi**
nếu ai thêm key này vào config, kèm lời giải thích, thay vì âm thầm bỏ qua.

## Khối `model`

| Key | Kiểu | Mặc định | Ý nghĩa | Ràng buộc |
|---|---|---|---|---|
| `model.name` | str | `resnet18` | Kiến trúc | `resnet18` |
| `model.pretrained` | bool | `false` | `true` = torchvision + ImageNet; `false` = tự viết, random init | — |
| `model.freeze_backbone` | bool | `false` | Chỉ có tác dụng khi `pretrained: true` | — |

`validate` cảnh báo nếu `freeze_backbone: true` mà `pretrained: false` — vô
nghĩa, vì không có backbone pretrain nào để freeze.

## Khối `training`

| Key | Kiểu | Mặc định | Ý nghĩa | Ràng buộc |
|---|---|---|---|---|
| `training.epochs` | int | `25` | Số epoch | ≥ 1 |
| `training.batch_size` | int | `32` | Số ảnh mỗi lần cập nhật | ≥ 1 |
| `training.lr` | float | `1.0e-3` | Learning rate | > 0 |
| `training.weight_decay` | float | `1.0e-4` | L2 regularization | ≥ 0 |
| `training.optimizer` | str | `adam` | `adam` hoặc `sgd` | — |
| `training.momentum` | float | `0.9` | Chỉ dùng khi `optimizer: sgd` | 0 ≤ x < 1 |
| `training.num_workers` | int | `2` | Worker của DataLoader. Đặt `0` trên Windows nếu lỗi spawn | ≥ 0 |
| `training.amp` | bool | `true` | Mixed precision, tự tắt khi không có CUDA | — |

### `training.scheduler`

| Key | Kiểu | Mặc định |
|---|---|---|
| `scheduler.name` | str | `reduce_on_plateau` |
| `scheduler.monitor` | str | `val_loss` |
| `scheduler.mode` | str | `min` |
| `scheduler.factor` | float | `0.5` |
| `scheduler.patience` | int | `3` |

`scheduler.name: none` để tắt.

### `training.checkpoint`

| Key | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `checkpoint.monitor` | str | `val_accuracy` | Chỉ số dùng để chọn best |
| `checkpoint.mode` | str | `max` | `max` cho accuracy, `min` cho loss |
| `checkpoint.save_best_only` | bool | `true` | Chỉ ghi `best.pth` khi cải thiện |

`validate` kiểm `mode` khớp với `monitor`: `val_accuracy` phải đi với `max`,
`val_loss` phải đi với `min`. Đặt sai thì checkpoint sẽ lưu đúng epoch tệ nhất,
và lỗi này không hề báo gì.

### `training.early_stopping`

| Key | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `early_stopping.enabled` | bool | `true` | Có theo dõi và log hay không |
| `early_stopping.stop` | bool | `false` | Có **dừng thật** hay chỉ log |
| `early_stopping.patience` | int | `7` | Số epoch chịu đựng |
| `early_stopping.min_delta` | float | `0.0` | Mức cải thiện tối thiểu để tính là tiến bộ |

Vì sao mặc định `stop: false`: xem [`03-training.md`](03-training.md) mục 6.

## Khối `eval`

| Key | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `eval.topk` | int | `3` | Số class in ra khi predict |
| `eval.n_top_confusions` | int | `10` | Số hàng trong `top_confusions.csv` |
| `eval.error_grid_size` | int | `16` | Số ảnh sai hiển thị trong `error_grid.png` |

---

## Bốn file config

| File | Dùng khi | Override gì |
|---|---|---|
| `base.yaml` | Không chạy trực tiếp, là nền cho 3 file kia | — |
| `resnet18_scratch.yaml` | Run thật, nhánh tự viết | `model.pretrained: false`, `training.lr: 1.0e-3` |
| `resnet18_pretrained.yaml` | Run thật, nhánh pretrain | `model.pretrained: true`, `training.lr: 1.0e-4` |
| `smoke.yaml` | Kiểm pipeline trước mỗi run thật | `n_per_class: 50`, `training.epochs: 2`, `data.img_size: 96` |

`smoke.yaml` **chỉ được override 3 thứ đó** (cộng `n_per_class` của từng
source). Nếu nó override thêm thì nó không còn kiểm đúng cấu hình thật nữa.

## Thông báo lỗi

`ConfigError` phải nói rõ **key nào, giá trị gì, kỳ vọng gì**:

```
ConfigError: data.split tổng bằng 0.95, phải bằng 1.0
  train=0.70  val=0.15  test=0.10
  sửa trong configs/base.yaml

ConfigError: training.checkpoint.mode='min' không khớp monitor='val_accuracy'
  accuracy càng cao càng tốt, nên mode phải là 'max'

ConfigError: data.augment.vertical_flip không được phép
  bàn tay lật dọc là tư thế không tồn tại trong ASL
  xem docs/specs/01-data-pipeline.md mục 8
```

Không bao giờ dùng `KeyError` trần hoặc `assert` không có message.
