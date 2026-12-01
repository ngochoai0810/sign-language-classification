# Hệ thống phân loại ngôn ngữ ký hiệu

Nhận một ảnh bàn tay đang làm ký hiệu chữ cái ASL và trả về chữ cái tương ứng
kèm độ tin cậy. **26 class (A–Z)**, PyTorch.

Đồ án cuối kỳ môn Deep Learning. Hai mô hình được so sánh:

| | Mô hình A | Mô hình B |
|---|---|---|
| Kiến trúc | ResNet-18 | ResNet-18 |
| Nguồn code | **tự viết** bằng `nn.Module` | `torchvision.models` |
| Trọng số đầu | ngẫu nhiên (Kaiming) | pretrain ImageNet |

Cùng kiến trúc, **chỉ khác trọng số khởi tạo** — nên chênh lệch kết quả quy
được hoàn toàn về việc pretrain.

---

## Trạng thái: CHƯA CÀI ĐẶT

| Phần | Trạng thái |
|---|---|
| Bộ spec `docs/specs/` | ✅ xong, 10 file |
| `configs/*.yaml` | ✅ xong, giá trị thật |
| `src/asl/**` | ⬜ stub (`raise NotImplementedError`) |
| `scripts/*.py` | ⬜ stub |
| `notebooks/*.ipynb` | ⬜ chỉ có markdown nêu từng bước |
| `tests/*.py` | ⬜ stub |

**Bắt đầu từ đâu:** đọc [`docs/specs/00-overview.md`](docs/specs/00-overview.md),
rồi cài đặt lần lượt theo spec 01 → 05.

---

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Trên Colab thì bỏ phần venv, chỉ cần `pip install albumentations imagehash torchinfo`
(torch và torchvision đã có sẵn).

## Tải dữ liệu

**Dataset đặt ngoài OneDrive**, tại `D:/asl-data`. Lý do: `processed/` chứa
khoảng 27.000 file ảnh nhỏ, OneDrive đồng bộ từng file một nên sẽ treo, và ổ
`C:` cũng chỉ còn ~17 GB. Đường dẫn khai trong `configs/base.yaml` khối `paths`.

Hai bộ công khai tải **tay** về:

| Nguồn | Đích | Dung lượng |
|---|---|---|
| [grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | `D:/asl-data/raw/public/grassknoted/` | ~1 GB |
| [ASL-HG](https://data.mendeley.com/datasets/j4y5w2c8w9) | `D:/asl-data/raw/public/asl_hg/` | 1,13 GB |

ASL-HG đã xác minh tải được (CC BY 4.0, không cần đăng nhập), nhưng Mendeley
chỉ cho tải cả gói nên phải lấy kèm bản tách nền MediaPipe dù chưa dùng tới.

Nếu máy khác không có ổ `D:`, đổi khối `paths` trong `configs/base.yaml` **và**
ba khoá `root` trong `data.sources`, cộng ba `root` trong `configs/smoke.yaml`.

Thêm 26 ảnh demo từ
[shreyagodhani645/asl-hand-alphabet-dataset](https://www.kaggle.com/datasets/shreyagodhani645/asl-hand-alphabet-dataset)
vào `data/demo/`. Bộ này chỉ có 26 ảnh nên **không train được**, nhưng là tập
demo tốt vì mô hình chưa từng thấy ảnh nào trong đó.

## Chạy pipeline — 6 bước

**Bước 0.** Mỗi thành viên tự chụp ảnh. Chụp **đủ cả 26 class**, đổi nền, ánh
sáng, góc tay giữa các lần.

```powershell
python scripts/00_capture_data.py --member <ten> --target-per-class 30
```

**Smoke test — bắt buộc trước mỗi run thật.** Khoảng 3 phút, kiểm pipeline
thông suốt. Bỏ bước này rồi chạy run thật 25 phút và hỏng ở phút thứ 24 là
chuyện đã xảy ra với rất nhiều nhóm.

```powershell
python scripts/01_prepare_data.py --config configs/smoke.yaml; python scripts/02_train.py --config configs/smoke.yaml
```

**Bước 1.** Chuẩn bị dữ liệu thật: ingest → clean → merge → split + pre-resize.

```powershell
python scripts/01_prepare_data.py --config configs/base.yaml
```

**Bước 2.** Train cả hai mô hình. Khoảng 25 phút mỗi run trên Colab T4.

```powershell
python scripts/02_train.py --config configs/resnet18_scratch.yaml
```

```powershell
python scripts/02_train.py --config configs/resnet18_pretrained.yaml
```

**Bước 3.** Đánh giá trên test set, sinh biểu đồ và confusion matrix.

```powershell
python scripts/03_evaluate.py --run outputs/runs/<run_id>
```

**Bước 4.** Bảng so sánh hai mô hình.

```powershell
python scripts/04_compare.py --runs outputs/runs/<run_a>,outputs/runs/<run_b>
```

**Bước 5.** Load best model và predict ảnh mới.

```powershell
python scripts/05_predict.py --ckpt outputs/runs/<run_id>/best.pth --dir data/demo
```

Chạy test:

```powershell
pytest tests/ -v
```

## Bộ spec

Mọi chi tiết nằm trong [`docs/specs/`](docs/specs/). Đọc `00` trước.

| Spec | Nội dung |
|---|---|
| [`00-overview.md`](docs/specs/00-overview.md) | Điểm vào. Pipeline, bảng module ↔ file ↔ spec, thứ tự thực hiện |
| [`01-data-pipeline.md`](docs/specs/01-data-pipeline.md) | Nguồn dữ liệu, webcam capture, làm sạch, gộp, chia tập, augmentation |
| [`02-models.md`](docs/specs/02-models.md) | ResNet-18 tự viết (BasicBlock, skip connection) và nhánh pretrain |
| [`03-training.md`](docs/specs/03-training.md) | Training loop, hyperparameter, checkpoint, điều kiện so sánh công bằng |
| [`04-evaluation.md`](docs/specs/04-evaluation.md) | Biểu đồ, confusion matrix, classification report, bảng so sánh |
| [`05-deployment.md`](docs/specs/05-deployment.md) | Load best model và predict, checklist trước khi demo |
| [`06-config-schema.md`](docs/specs/06-config-schema.md) | Mọi key YAML: kiểu, mặc định, ràng buộc |
| [`07-conventions.md`](docs/specs/07-conventions.md) | Quy ước code, logging, reproducibility |
| [`08-viva-qa.md`](docs/specs/08-viva-qa.md) | 11 câu hỏi vấn đáp và nơi lấy số liệu trả lời |
| [`09-open-decisions.md`](docs/specs/09-open-decisions.md) | Quyết định còn treo, cần chốt với thầy |

## Cấu trúc

```
configs/     4 file YAML: base + 2 run + smoke
docs/specs/  bộ spec, 10 file
src/asl/     logic: config, data, models, engine, reporting, inference
scripts/     CLI mỏng, chỉ parse args rồi gọi src/
notebooks/   EDA, train+so sánh, demo
tests/       3 file, kiểm những thứ sai âm thầm
data/        gitignored
outputs/     gitignored, một folder mỗi run
```

## Việc cần chốt với thầy

Bốn điều còn treo, chi tiết ở
[`09-open-decisions.md`](docs/specs/09-open-decisions.md):


1. **Tỉ lệ split** — spec dùng 70/15/15, cần xác nhận lại.
2. **`HorizontalFlip`** — có gộp tay trái/phải không (ảnh hưởng chữ J và Z).

## Lưu ý

- Không commit `data/`, `outputs/`, `*.pth`. Chia sẻ checkpoint qua Drive và
  ghi link vào đây.
- Không sửa file trong `raw/`.
- Trên Colab, **không** để `processed/` trên Google Drive — ghi hàng chục nghìn
  file nhỏ lên Drive rất chậm, đúng lý do đã đưa dataset ra khỏi OneDrive.
  Cache `raw/` trên Drive (vài file zip) rồi giải nén vào đĩa local của máy ảo.
