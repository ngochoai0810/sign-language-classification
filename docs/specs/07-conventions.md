# 07 — Quy ước code

Những quy ước này áp cho mọi file trong `src/`, `scripts/` và `tests/`.

---

## 1. Python và kiểu

- Python **3.10+** (dùng `str | None`, `list[str]` chứ không `Optional[str]`,
  `List[str]`).
- **Type hint đầy đủ** cho mọi hàm public: tham số và giá trị trả về.
- Docstring **Google style**, viết bằng tiếng Việt, và dòng đầu của mỗi module
  phải trỏ về spec của nó:

```python
"""Chia dữ liệu đã gộp thành train / val / test và pre-resize.

Spec: docs/specs/01-data-pipeline.md mục 7
"""
```

Nhờ dòng `Spec:` đó, đọc bất kỳ file nào cũng biết ngay đi tra ở đâu.

## 2. Không hardcode

| Không bao giờ viết | Thay bằng |
|---|---|
| `img_size = 224` | `cfg.data.img_size` |
| `"data/processed/train"` | `cfg.paths.processed / "train"` |
| `classes = ["A", "B", ...]` | `cfg.data.classes` |
| `num_classes = 26` | `len(cfg.data.classes)` |
| `mean=[0.485, ...]` | `cfg.data.normalize.mean` |

Một con số lặp ở hai chỗ là một con số sẽ lệch nhau. Đặc biệt `img_size` và
`class_names`: lệch là demo sai mà không báo lỗi.

Dùng `pathlib.Path`, không nối chuỗi path. Không `os.path.join`.

## 3. `scripts/` là CLI mỏng

Mỗi file trong `scripts/` dài khoảng 20–30 dòng và chỉ làm 3 việc:

1. `argparse` parse tham số
2. `load_config`
3. Gọi **một** hàm trong `src/asl/`

Không vòng lặp, không điều kiện nghiệp vụ, không tính toán. Lý do: logic nằm
trong `src/` thì notebook, test và script đều gọi được cùng một đường, nên
không có chuyện train và deploy chạy hai nhánh code khác nhau.

Mọi script chạy được từ gốc dự án:

```powershell
python scripts/02_train.py --config configs/smoke.yaml
```

và có `--help` mô tả rõ từng tham số.

## 4. Reproducibility

`set_seed(cfg.project.seed)` gọi ở **đầu mọi script**, trước khi tạo bất cứ gì:

```python
random.seed(seed)
numpy.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Thêm nữa:
- DataLoader nhận `generator=torch.Generator().manual_seed(seed)` và
  `worker_init_fn` seed theo `worker_id`, nếu không mỗi worker sẽ augment theo
  một chuỗi random khác nhau mỗi lần chạy.
- `split.py` dùng `random.Random(seed)` **riêng**, không dùng global random —
  để việc chia tập không bị ảnh hưởng bởi những chỗ khác có gọi random.

`cudnn.benchmark = False` làm chậm một chút nhưng đổi lại kết quả tái lập được.
Với đồ án cần bảo vệ con số thì đây là đánh đổi đúng.

## 5. Logging

Dùng `logging`, không `print`, trừ trong `scripts/` khi in bảng kết quả cho
người đọc.

Cấu hình một chỗ trong `src/asl/config.py`:
- Ra `stdout` ở mức `INFO`
- Ra `outputs/runs/<run_id>/train.log` ở mức `DEBUG`
- Format: `%(asctime)s | %(levelname)-7s | %(name)s | %(message)s`

Những gì **phải** log:

| Khi nào | Log gì |
|---|---|
| Đầu mỗi script | Config đã dùng (đường dẫn + các key quan trọng), seed, device |
| Sau ingest mỗi nguồn | `IngestReport`: tìm thấy bao nhiêu, giữ bao nhiêu, bỏ bao nhiêu và vì sao |
| Sau clean | Số ảnh bỏ theo từng lý do |
| Sau split | Bảng đếm theo `(split, source)` |
| Mỗi epoch | `epoch N/25 | train_loss=… acc=… | val_loss=… acc=… | lr=… | 112s` |
| Khi lưu best | `val_accuracy cải thiện 0.9120 -> 0.9341, đã lưu best.pth` |
| Khi nạp checkpoint | `run_id`, `epoch`, `val_acc` của checkpoint |

Dùng `tqdm` cho progress bar trong vòng lặp batch, nhưng `tqdm` không thay thế
log — log vẫn phải ghi dòng tổng kết mỗi epoch vào file.

## 6. Xử lý lỗi

- Lỗi config → `ConfigError` với thông báo nói rõ key, giá trị, kỳ vọng. Xem
  [`06-config-schema.md`](06-config-schema.md) phần cuối.
- Thiếu dữ liệu → báo lỗi ngay ở đầu script, kèm **câu hướng dẫn làm gì tiếp**:
  ```
  FileNotFoundError: không tìm thấy data/interim/split_manifest.csv
    chạy trước: python scripts/01_prepare_data.py --config configs/base.yaml
  ```
- Ảnh lỗi khi đọc → **không** làm sập cả run. Log warning, đếm vào report, bỏ
  qua ảnh đó.
- Không bao giờ `except: pass`. Bắt đúng loại exception cần bắt.

## 7. Cấu trúc import

`src/asl/` là một package. Chạy script từ gốc dự án thì thêm vào đầu mỗi file
trong `scripts/`:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
```

Hoặc cài ở chế độ editable (`pip install -e .`) nếu nhóm muốn gọn hơn. Chọn một
cách và dùng nhất quán.

Import tuyệt đối trong `src/`: `from asl.data.transforms import build_eval_tf`,
không dùng `from ..data.transforms import ...`.

## 8. Test

Ba test trong `tests/`, chạy bằng `pytest`. Chúng không kiểm accuracy — chúng
kiểm những thứ sai âm thầm:

| File | Kiểm |
|---|---|
| `test_split.py` | Không ảnh nào xuất hiện ở hai split; tỉ lệ đúng ±1%; mọi ảnh của một `(member, class)` nằm cùng một split; mỗi split có đủ cả 26 class |
| `test_transforms.py` | `build_eval_tf` cho ra **đúng cùng** tensor khi gọi 2 lần trên cùng ảnh; `build_train_tf` cho ra tensor **khác nhau**; cả hai ra shape `(3, img_size, img_size)` |
| `test_model_shapes.py` | Cả hai nhánh: input `(2, 3, 224, 224)` → output `(2, 26)`; số tham số nhánh scratch trong khoảng 11,1–11,3 triệu; forward không lỗi với `img_size=96` |

`test_split.py` dùng một `split_manifest.csv` nhỏ sinh tạm, không cần dataset
thật, nên chạy được trên máy chưa tải dữ liệu.

## 9. Những gì **không** làm

- Không commit `data/` và `outputs/` — đã có trong `.gitignore`.
- Không commit `best.pth` (vài chục MB). Chia sẻ qua Drive, và ghi link vào
  README.
- Không sửa file trong `data/raw/`.
- Không gọi `torchvision.models` trong `resnet18_scratch.py`.
- Không viết lại transform trong `predict.py`.
- Không xem kết quả test rồi quay lại chỉnh hyperparameter.
