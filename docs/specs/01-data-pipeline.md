# 01 — Pipeline dữ liệu

**Mục tiêu.** Biến 3 nguồn ảnh rời rạc thành 3 folder `train` / `val` / `test`
sạch, cân bằng, đã resize, kèm một file manifest ghi rõ mỗi ảnh đi đâu và từ
đâu tới.

> **Đường dẫn trong file này là tên logic.** Chỗ thật nằm trong `cfg.paths`,
> hiện trỏ sang `D:/asl-data` — ngoài OneDrive, vì `processed/` chứa khoảng
> 27.000 file ảnh nhỏ mà OneDrive đồng bộ từng file nên sẽ treo. Đọc `data/...`
> ở đây là `cfg.paths.*` tương ứng, không phải folder trong dự án.

**Input.**
- `<raw_public>/grassknoted/` — tải tay từ Kaggle, ~1 GB
- `<raw_public>/asl_hg/` — tải tay từ Mendeley, 1,13 GB (một zip, không tải lẻ được)
- `<raw_self>/` — do bước 0 sinh ra

**Output.**
- `<processed>/{train,val,test}/<class>/*.jpg` — ảnh đã resize về `img_size`
- `<interim>/split_manifest.csv` — bảng gốc của mọi quyết định chia tập
- `<interim>/clean_report.csv` — thống kê làm sạch
- `<interim>/ingest_report.csv` — thống kê ingest từng nguồn

**Ràng buộc.**
- `data/raw/` là **bất khả xâm phạm**: không script nào được ghi hay sửa vào đó.
  Mọi thứ sinh ra đi vào `interim/` hoặc `processed/`.
- Toàn bộ pipeline phải **tái lập được**: chạy lại với cùng `seed` phải cho ra
  đúng cùng một `split_manifest.csv`.
- Chạy được với `configs/smoke.yaml` trong dưới 1 phút.

**Tiêu chí hoàn thành.** `python scripts/01_prepare_data.py --config
configs/base.yaml` chạy xong, `tests/test_split.py` pass, và bảng đếm trong
`01_eda.ipynb` khớp với `split_manifest.csv`.

---

## 1. Tập nhãn chuẩn (canonical labels)

26 chữ `A` … `Z`, khai báo **một chỗ duy nhất** trong `base.yaml`:

```yaml
data:
  classes: [A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z]
```

Quy tắc:

- Mọi nguồn phải map tên folder của nó về danh sách này.
- Ảnh thuộc class **ngoài** danh sách thì **bỏ, kèm log đếm số ảnh đã bỏ** vào
  `ingest_report.csv`. Không được bỏ im lặng — nếu một nguồn bị bỏ 90% ảnh thì
  nhóm cần biết ngay.
- Thứ tự index là `sorted(classes)`, tức `A=0, B=1, …, Z=25`.
- `class_names` được ghi vào `outputs/runs/<run_id>/class_names.json` ở bước
  train, và **cũng nhúng vào `best.pth`**. Inference đọc từ checkpoint, không
  hardcode. Xem [`05-deployment.md`](05-deployment.md).

> **Vì sao phải khắt khe chỗ này.** Nếu lúc train thứ tự class là `[A, B, C…]`
> mà lúc predict lại là `[A, B, C…]` đọc từ `os.listdir()` (không sort), thì
> model sẽ trả về chữ sai mà không báo lỗi gì. Đây là lỗi im lặng khó phát hiện
> nhất của cả pipeline.

## 2. Nguồn dữ liệu

| Nguồn | Link | Số ảnh gốc | Class gốc | Lấy bao nhiêu | Prefix |
|---|---|---|---|---|---|
| `grassknoted/asl-alphabet` | [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | ~87.000, 200×200 | 29 (A–Z + space/del/nothing) | 500/class × 26 = 13.000 | `pub1_` |
| `ASL-HG` | [Mendeley](https://data.mendeley.com/datasets/j4y5w2c8w9) | 36.000 (1.000/class, 10 người) | 36 (A–Z + 0–9) | 500/class × 26 = 13.000 | `pub2_` |
| Tự chụp (webcam) | — | — | 26 | lấy hết, ≥30/class | `self_` |

Tổng mục tiêu: **~27.000 ảnh, 26 class**.

### Vì sao cần hai nguồn công khai

`grassknoted` chỉ do **2 người** chụp, nền và ánh sáng gần như không đổi. Train
riêng trên nó thì test accuracy sẽ rất cao (99%+) nhưng mô hình học **nền** chứ
không học hình bàn tay, nên predict sai hẳn trên ảnh webcam của nhóm — đúng lúc
demo trực tiếp trước thầy.

`ASL-HG` có **10 tình nguyện viên**, chụp cả trong nhà và ngoài trời, nên đa
dạng về ánh sáng, nền, màu da và hướng tay. Nó vá được chỗ đó.

Chênh lệch accuracy giữa hai nguồn được đo riêng ở bước đánh giá
(`metrics_by_source.csv`) và là một đoạn nhận xét có giá trị trong báo cáo.

### Nguồn dự phòng

**Đã tải và giải nén 2026-12-12.** Thực tế trên đĩa, sau khi bỏ hai tầng bọc
(`ASL-HG .../ASL_HG_36000/ASL_Raw_Images.zip`, rồi `asl_dataset/` bên trong):

```
D:/asl-data/raw/public/asl_hg/<0..9, A..Z>/P<n>_<CLASS>_<idx>.jpg
```

36 folder × 1.000 ảnh = 36.000. Riêng 26 chữ cái là **26.000 ảnh**, do **10
người** chụp, mỗi người đúng 100 ảnh mỗi class. Toàn bộ 26.000 tên file khớp
mẫu `P<n>_<CLASS>_<idx>.jpg`, không có ngoại lệ.

`grassknoted` cũng lồng hai tầng khi giải nén
(`asl_alphabet_train/asl_alphabet_train/<class>/`); đã đưa về đúng một tầng.

**Đã xác minh 2026-12-01:** `ASL-HG` tải được, công khai CC BY 4.0, không cần
đăng nhập. Nhưng Mendeley **chỉ cho tải cả gói 1,13 GB**, không tải lẻ từng
file, nên buộc phải tải kèm cả `ASL_Processed_Images.zip` (bản tách nền
MediaPipe) dù hai run chính chỉ dùng bản raw. Mặt tích cực: thí nghiệm phụ ở
[`09-open-decisions.md`](09-open-decisions.md) mục 6 không tốn thêm lần tải nào.

Nên **không cần** nguồn dự phòng. Nếu về sau vẫn muốn đổi:
[`American Hand Signs`](https://data.mendeley.com/datasets/37p5dgwsk4)
(17.600 ảnh 300×300, nền và ánh sáng đa dạng, nhẹ hơn nhiều). Adapter đã viết
sẵn; đổi nguồn chỉ là đổi một mục trong `base.yaml`.

## 3. `sources.py` — ingest adapter

Mỗi nguồn là một hàm cùng chữ ký:

```python
def ingest(src_root: Path, dst_root: Path, cfg: Config) -> IngestReport
```

`IngestReport` là một dataclass gồm: `source_name`, `n_found`, `n_kept`,
`n_skipped_unknown_class`, `n_skipped_unreadable`, `per_class_counts: dict[str, int]`.

| Nguồn | Cấu trúc gốc | Việc cần làm |
|---|---|---|
| `grassknoted` | `asl_alphabet_train/<A..Z,space,del,nothing>/*.jpg` | Bỏ 3 folder `space`/`del`/`nothing`. Subsample ngẫu nhiên `n_per_class` **theo seed**. Prefix `pub1_` |
| `asl_hg` | `<A..Z,0..9>/P<n>_<CLASS>_<idx>.jpg`, 36 folder × 1.000 ảnh | Bỏ 10 folder chữ số. **Đọc `P<n>` ra cột `member`** — cần cho quy tắc chia ở mục 7. Subsample `n_per_class` **theo người** (lấy đều mỗi người), không bốc ngẫu nhiên cả đống. Prefix `pub2_` |
| `american_hand_signs` (dự phòng) | ~29 class, 300×300 | Map tên folder về A–Z, bỏ class ngoài danh sách. Subsample. Prefix `pub2_` |
| `self_collected` | `<A..Z>/<member>_<idx>.jpg` | Lấy **hết**, không subsample. Prefix `self_` |
| `imagefolder` (mặc định) | `<root>/<class_name>/*.{jpg,jpeg,png}` | Adapter chung cho nguồn mới bất kỳ |

Adapter `imagefolder` tồn tại để **thêm nguồn mới chỉ cần thêm một mục trong
`base.yaml`**, không phải viết code:

```yaml
data:
  sources:
    - name: grassknoted
      adapter: grassknoted
      root: D:/asl-data/raw/public/grassknoted/asl_alphabet_train
      prefix: pub1_
      n_per_class: 500
    - name: asl_hg
      adapter: asl_hg
      root: D:/asl-data/raw/public/asl_hg
      prefix: pub2_
      n_per_class: 500
    - name: self_collected
      adapter: imagefolder
      root: D:/asl-data/raw/self_collected
      prefix: self_
      n_per_class: null        # null = lấy hết
```

**Prefix giữ nguyên trong tên file suốt pipeline.** Nhờ vậy ở bất cứ bước nào
cũng truy được một ảnh từ nguồn nào — cần cho câu hỏi vấn đáp "phần nào nhóm tự
thu thập" và cho `metrics_by_source.csv`.

Tên file sau ingest: `<prefix><class>_<6 chữ số>.jpg`, ví dụ `pub1_A_000417.jpg`,
`self_K_000003.jpg`.

## 4. `capture_webcam.py` — tự thu thập dữ liệu

Thầy nhấn mạnh đây là phần được đánh giá cao, nên làm cho dễ dùng để cả nhóm
thật sự chụp đủ.

**Giao diện** — một cửa sổ OpenCV hiện hình webcam, kèm overlay:

```
  ┌──────────────────────────────────────────┐
  │  CLASS: K          (7/26)                │
  │  Đã chụp: 18 / 30                        │
  │  Thành viên: <ten>                       │
  │                                          │
  │        [ hình webcam ở đây ]              │
  │                                          │
  │  SPACE chụp 1   |  c  chụp liên tục 10   │
  │  n  class sau   |  p  class trước        │
  │  q  thoát                                │
  └──────────────────────────────────────────┘
```

**Phím:**

| Phím | Tác dụng |
|---|---|
| `SPACE` | Chụp 1 ảnh vào class hiện tại |
| `c` | Chụp liên tục `burst_count` ảnh (mặc định 10), giãn `burst_delay` giây (mặc định 0.3) |
| `n` / `p` | Sang class sau / trước |
| `q` | Thoát, in bảng tổng kết |

**Tham số CLI:** `--member <tên>` (bắt buộc), `--target-per-class <int>`
(mặc định 30), `--camera <int>` (mặc định 0).

**Lưu:** `data/raw/self_collected/<class>/<member>_<idx>.jpg`, `idx` đánh số
tiếp tục từ số lớn nhất đã có, nên chạy lại nhiều lần không ghi đè.

**Hướng dẫn phải in ra khi khởi động** (và ghi trong README):
- Mỗi thành viên chụp **đủ cả 26 class**, không chia nhau mỗi người vài chữ —
  nếu chia thì mỗi class chỉ có một bàn tay và model không học được sự đa dạng.
- Trong một burst, **đổi nền, đổi khoảng cách, đổi góc tay, đổi ánh sáng**.
  10 ảnh giống hệt nhau thì giá trị bằng 1 ảnh.
- Không để tay chạm viền khung hình.

**Không có webcam?** Dùng `--import-dir <folder>` để nạp ảnh chụp bằng điện
thoại: đọc mọi ảnh trong folder, hỏi class cho từng ảnh, resize, rồi lưu theo
đúng quy ước trên.

## 5. `clean.py` — làm sạch

Chạy trên `data/interim/merged/` sau khi ingest.

| Việc | Cách làm |
|---|---|
| Ảnh không decode được | Mở bằng `cv2.imread`, `None` thì bỏ |
| Ảnh quá nhỏ | Bỏ nếu `min(h, w) < 64` |
| Ảnh trùng | Tính **perceptual hash** (`imagehash.phash`, hoặc dHash 64-bit tự viết). Hai ảnh có Hamming distance ≤ 3 coi là trùng, giữ ảnh đầu |
| Ảnh grayscale | Convert sang 3 channel RGB, không bỏ |
| Class lệch | **Cảnh báo** (không bỏ) nếu số ảnh một class lệch hơn 2× so với median |

**Lưu ý về dedup:** chỉ dedup **trong cùng một class**, không dedup chéo class.
Hai ký hiệu khác nhau có thể có phash gần nhau nếu nền giống nhau, và bỏ oan sẽ
làm lệch dữ liệu.

Xuất `data/interim/clean_report.csv` với cột:
`class, source, n_before, n_unreadable, n_too_small, n_duplicate, n_after`.

## 6. `merge.py` — gộp nguồn

Gộp cả 3 nguồn vào `data/interim/merged/<class>/`, giữ nguyên prefix nguồn
trong tên file. Việc duy nhất của bước này là copy (hoặc hardlink để tiết kiệm
đĩa) và đếm.

Sau merge, in bảng số ảnh mỗi class **tách theo nguồn** ra stdout — nhóm cần
thấy ngay nếu một nguồn bị thiếu hẳn một class nào.

## 7. `split.py` — chia tập

**Tỉ lệ:** 70% train / 15% validation / 15% test. Lấy từ
`cfg.data.split = {train: 0.70, val: 0.15, test: 0.15}`, tổng phải bằng 1.0,
nếu không `config.py` báo lỗi.

| Tập | Dùng để | Tỉ lệ |
|---|---|---|
| Train | Mô hình học trọng số | 70% |
| Validation | Chọn epoch / checkpoint tốt nhất, chỉnh tham số | 15% |
| Test | Đánh giá cuối cùng, **chỉ dùng 1 lần** | 15% |

### Quy tắc chia — đọc kỹ, đây là chỗ dễ sai nhất

1. **Stratified theo cặp `(class, source)`**, không phải chỉ theo class.
   Nếu chỉ stratify theo class thì test set có thể gần như toàn ảnh
   `grassknoted` (vì nó nhiều ảnh nhất), và `metrics_by_source.csv` mất ý nghĩa.
   Chia theo cặp đảm bảo mỗi split đều có đủ ảnh từ cả 3 nguồn theo đúng tỉ lệ.

2. **Nhóm theo `(người chụp, class)`, áp cho CẢ `self_collected` VÀ `asl_hg`** —
   toàn bộ ảnh của một người cho một class phải nằm **cùng một split**. Ảnh
   chụp liên tiếp trong một buổi gần giống nhau; nếu ảnh thứ 3 vào train và ảnh
   thứ 4 vào test thì test accuracy bị thổi phồng. Đây là **data leakage**.

   `asl_hg` cần quy tắc này y như ảnh nhóm tự chụp: nó do **10 tình nguyện
   viên** chụp, mỗi người đúng 100 ảnh mỗi class, và định danh người chụp nằm
   ngay trong tên file (`P1_A_001.jpg` … `P10_Z_100.jpg`). Bỏ qua chỗ này là
   100 ảnh gần giống nhau của cùng một bàn tay bị rải khắp train, val và test.

   Mỗi `(người, class)` là một nhóm 100 ảnh, 10 nhóm mỗi class, nên 70/15/15
   rơi vào khoảng 7 người train / 1–2 val / 1–2 test cho mỗi class — vừa giữ
   đúng tỉ lệ, vừa khiến tập test là **người mô hình chưa từng thấy**.

   `grassknoted` không áp được quy tắc này: nó chỉ có 2 người chụp và tên file
   không cho biết ai, nên không tách được.

3. `seed` từ config, dùng `random.Random(seed)` riêng, không dùng global random.

4. **Pre-resize**: ghi ảnh vào `processed/` ở đúng `cfg.data.img_size`
   (`cv2.INTER_AREA` khi thu nhỏ). Mỗi epoch khỏi phải decode và resize lại
   ~19.000 ảnh — tiết kiệm khoảng 30% thời gian train và tránh nghẽn CPU trên
   Colab, nơi chỉ có 2 worker.

### `split_manifest.csv`

Đây là **bằng chứng** để trả lời câu hỏi vấn đáp "chia tập thế nào".

| Cột | Nội dung |
|---|---|
| `path` | Đường dẫn trong `data/processed/` |
| `src_path` | Đường dẫn gốc trong `data/interim/merged/` |
| `class` | Một trong 26 chữ |
| `split` | `train` / `val` / `test` |
| `source` | `grassknoted` / `asl_hg` / `self_collected` |
| `member` | Người chụp. Tên thành viên với `self_collected`, `P1`…`P10` với `asl_hg`, rỗng với `grassknoted` |

`path` và `src_path` được tính từ thư mục chứa manifest, ví dụ
`../processed/train/A/pub1_A_000417.jpg`. Giữ nguyên cấu trúc thư mục khi
chuyển cả bộ dữ liệu sang máy khác. Dùng `resolve_manifest_path()` trong
`asl.data.split` để đọc đường dẫn. Trên Windows, đường dẫn qua ổ đĩa khác
được lưu dưới dạng tuyệt đối.

## 8. `transforms.py` — augmentation

Hai hàm:

```python
def build_train_tf(cfg: Config) -> A.Compose
def build_eval_tf(cfg: Config) -> A.Compose
```

**Train** (chỉ train, không áp cho val/test):

```python
A.Compose([
    A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.7),
    A.HorizontalFlip(p=0.5),                 # xem cảnh báo bên dưới
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                         val_shift_limit=15, p=0.5),
    A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15, rotate_limit=0, p=0.5),
    A.Resize(cfg.data.img_size, cfg.data.img_size),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
```

**Eval** (val và test, và **cả inference**):

```python
A.Compose([
    A.Resize(cfg.data.img_size, cfg.data.img_size),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
```

Mọi phép biến đổi, xác suất và biên độ đều đọc từ `cfg.data.augment`, không
hardcode trong code. Xem [`06-config-schema.md`](06-config-schema.md).

### Vì sao không augment val và test

Validation dùng để **chọn** epoch tốt nhất, nên phải là một thước đo ổn định —
augment làm nó dao động ngẫu nhiên giữa các epoch và ta sẽ chọn sai epoch.
Test mô phỏng **dữ liệu thật** lúc triển khai; augment nó là tự lừa mình.

### Hai cảnh báo bắt buộc đọc

**`VerticalFlip` — tuyệt đối không dùng.** Bàn tay lật dọc là tư thế không tồn
tại trong ASL. Thêm nó vào là dạy mô hình học những ảnh sẽ không bao giờ gặp.

**`HorizontalFlip` — còn treo.** Lật ngang biến tay phải thành tay trái. Nó chỉ
hợp lệ nếu nhóm chấp nhận gộp tay trái và tay phải thành cùng một nhãn. Nhưng
các chữ có hướng như **J** và **Z** (vốn là ký hiệu có chuyển động) có thể bị
ảnh hưởng. Mặc định spec đặt `p=0.5`, và việc này nằm trong
[`09-open-decisions.md`](09-open-decisions.md) mục 3 để nhóm chốt với thầy.

Nếu quyết định bỏ, đặt `augment.horizontal_flip.p: 0.0` trong config — không
sửa code.

## 9. `dataset.py` — Dataset và DataLoader

```python
class ASLDataset(torch.utils.data.Dataset):
    """Đọc từ split_manifest.csv, lọc theo split."""
    def __init__(self, manifest_path: Path, split: str,
                 classes: list[str], transform: A.Compose) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]: ...

def build_dataloaders(cfg: Config) -> dict[str, DataLoader]
    """Trả về {'train': ..., 'val': ..., 'test': ...}"""
```

Chi tiết:
- Đọc ảnh bằng `cv2.imread` rồi `cv2.cvtColor(..., COLOR_BGR2RGB)` — Albumentations
  nhận RGB. Quên bước này thì màu bị đảo và pretrain mất tác dụng.
- Dataset cũng lưu `self.sources` và `self.members` song song với nhãn, để bước
  đánh giá tính được accuracy tách theo nguồn.
- `shuffle=True` chỉ cho train. `drop_last=False`.
- `num_workers` từ config (mặc định 2 trên Colab, 0 trên Windows nếu gặp lỗi
  spawn). `pin_memory=True` khi có CUDA.

## 10. EDA bắt buộc trước khi train

`notebooks/01_eda.ipynb` phải có, và phải chạy **trước** khi train:

1. Bảng số ảnh mỗi class **tách theo nguồn** (26 hàng × 3 cột + tổng).
2. Bar chart phân bố class, để thấy mức cân bằng.
3. Tỉ lệ ảnh tự thu thập trên tổng — con số này sẽ bị hỏi lúc vấn đáp.
4. Lưới ảnh mẫu: 26 class × 3 nguồn, để mắt thường thấy ngay sự khác biệt về
   nền giữa `grassknoted` và `asl_hg`.
5. Ví dụ augmentation: cùng một ảnh qua `build_train_tf()` 8 lần.
6. Bảng đếm theo `split` để xác nhận tỉ lệ 70/15/15 đúng.

## Câu hỏi vấn đáp liên quan

| Câu hỏi | Lấy câu trả lời ở đâu |
|---|---|
| Dữ liệu lấy từ đâu, bao nhiêu class, mỗi class bao nhiêu ảnh? | `clean_report.csv`, bảng 1 trong `01_eda.ipynb` |
| Phần nào nhóm tự thu thập? | Cột `source` trong `split_manifest.csv`; tỉ lệ ở mục 3 của EDA |
| Chia train/val/test tỉ lệ nào? | `cfg.data.split`, xác nhận bằng bảng 6 trong EDA |
| Vì sao cần tập validation riêng? | Mục 7 và "Vì sao không augment val và test" ở trên |
| Dùng những phép augmentation nào? | Mục 8 |
| Vì sao không augment tập test? | Mục 8, phần giải thích |
| Làm sao biết không bị data leakage? | Mục 7 quy tắc 2, và `tests/test_split.py` |
