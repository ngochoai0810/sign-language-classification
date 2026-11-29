# 03 — Huấn luyện

**Mục tiêu.** Train một mô hình theo config, theo dõi loss và accuracy trên cả
train và validation từng epoch, lưu lại checkpoint tốt nhất.

**Input.** Một file config (`configs/resnet18_scratch.yaml` hoặc
`configs/resnet18_pretrained.yaml`), cộng `data/processed/` và
`data/interim/split_manifest.csv` do bước 1 sinh ra.

**Output.** `outputs/runs/<run_id>/` gồm:

| File | Nội dung |
|---|---|
| `config.yaml` | Bản copy config đã dùng, sau khi merge và resolve |
| `best.pth` | Checkpoint tại epoch có `val_accuracy` cao nhất |
| `last.pth` | Checkpoint epoch cuối |
| `history.csv` | Một hàng mỗi epoch |
| `model_summary.txt` | Bảng layer và số tham số |
| `class_names.json` | 26 tên class theo đúng thứ tự index |
| `train.log` | Toàn bộ log |

**Ràng buộc.** Training loop **viết tay**, không dùng PyTorch Lightning hay
trainer có sẵn — đây là phần thầy sẽ hỏi.

**Tiêu chí hoàn thành.** Chạy được với `smoke.yaml` trong ~1 phút và sinh đủ
mọi file trên; `best.pth` load lại được bằng `05_predict.py`.

---

## 1. Các khái niệm phải hiểu

| Khái niệm | Nghĩa |
|---|---|
| **Epoch** | Một lượt mô hình học qua **toàn bộ** tập train |
| **Batch size** | Số ảnh đưa vào mỗi lần cập nhật trọng số. 27.000 ảnh với batch 32 nghĩa là ~590 lần cập nhật mỗi epoch |
| **Learning rate** | Độ lớn mỗi bước điều chỉnh trọng số. Quá lớn thì loss nhảy loạn, quá nhỏ thì học rất chậm |
| **Checkpoint** | Bản lưu trọng số tại một thời điểm. Ta chỉ lưu khi `val_accuracy` tốt hơn lần trước (`save_best_only`) |
| **Overfitting** | Train accuracy tăng tiếp mà validation accuracy đi ngang hoặc giảm. Mô hình học thuộc tập train thay vì học quy luật |
| **Early stopping** | Tự dừng khi validation không cải thiện sau vài epoch |

Checkpoint và overfitting liên quan trực tiếp: nhờ `save_best_only`, ta giữ
được trọng số ở epoch tốt **trước khi** mô hình bị overfit, dù vẫn train tiếp
để có biểu đồ đầy đủ.

## 2. Training loop — `trainer.py`

```python
def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None) -> dict[str, float]
def validate(model, loader, criterion, device) -> dict[str, float]
def fit(cfg: Config) -> Path
    """Train trọn vẹn một run. Trả về đường dẫn outputs/runs/<run_id>."""
```

Một epoch train:

```
model.train()
cho mỗi batch (images, labels) trong train_loader:
    images, labels -> device
    optimizer.zero_grad(set_to_none=True)
    với autocast (nếu có CUDA):
        logits = model(images)
        loss   = criterion(logits, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    cộng dồn loss và số dự đoán đúng
trả về {'loss': ..., 'acc': ...}
```

Một epoch validate:

```
model.eval()
với torch.no_grad():
    cho mỗi batch: forward, tính loss, đếm đúng
trả về {'loss': ..., 'acc': ...}
```

Hai chỗ **bắt buộc** không được quên:

- `model.train()` / `model.eval()` — ảnh hưởng BatchNorm (dùng thống kê batch
  hay thống kê chạy) và Dropout. Quên `eval()` thì val accuracy sai lệch và dao
  động vô cớ.
- `torch.no_grad()` khi validate — không cần gradient, bỏ nó ra thì tốn gấp đôi
  bộ nhớ và chậm hơn nhiều.

## 3. Hyperparameter mặc định

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `epochs` | `25` | Trong khoảng 20–30 mà đề bài yêu cầu |
| `batch_size` | `32` | Giảm xuống 16 nếu hết VRAM |
| `img_size` | `224` | Kích thước ImageNet, giữ nguyên cho cả hai nhánh |
| `optimizer` | `Adam` | |
| `lr` (scratch) | `1e-3` | Trọng số random cần bước lớn hơn |
| `lr` (pretrained) | `1e-4` | Nhỏ hơn 10× để không phá trọng số ImageNet |
| `weight_decay` | `1e-4` | |
| `scheduler` | `ReduceLROnPlateau(mode='min', factor=0.5, patience=3)` trên `val_loss` | |
| `criterion` | `CrossEntropyLoss` | Tự áp softmax, nên model trả logit |
| `num_workers` | `2` | Colab chỉ có 2 CPU; đặt `0` trên Windows nếu lỗi spawn |
| `amp` | `true` khi có CUDA | `torch.amp.autocast` + `GradScaler`, nhanh hơn ~40% |

Hai nhánh **chỉ khác nhau ở `lr` và `pretrained`**. Mọi thứ còn lại giống nhau.

## 4. Chạy smoke test trước — bắt buộc

```powershell
python scripts/02_train.py --config configs/smoke.yaml
```

`smoke.yaml` dùng 50 ảnh/class, 2 epoch, ảnh 96×96 — khoảng 1 phút. Nó không
cho kết quả khoa học nào; mục đích duy nhất là kiểm **pipeline thông suốt**:
đường dẫn đúng, dataloader chạy, forward không lỗi shape, checkpoint ghi được,
`03_evaluate.py` và `05_predict.py` đọc lại được.

Bỏ bước này rồi chạy run thật 25 phút và hỏng ở phút thứ 24 là chuyện đã xảy ra
với rất nhiều nhóm. Mọi script phải chạy được với config này.

## 5. Checkpoint — `checkpoint.py`

```python
def save_checkpoint(path: Path, model, optimizer, epoch: int,
                    val_acc: float, cfg: Config,
                    class_names: list[str]) -> None
def load_checkpoint(path: Path, map_location="cpu") -> dict
```

`best.pth` là một dict chứa:

| Key | Vì sao cần |
|---|---|
| `state_dict` | Trọng số mô hình |
| `optimizer_state` | Để resume train nếu Colab ngắt |
| `epoch` | Trả lời câu hỏi "mô hình tốt nhất ở epoch mấy" |
| `val_acc` | Giá trị đã chọn checkpoint theo |
| `class_names` | **Quan trọng nhất** — inference đọc từ đây, không hardcode |
| `img_size` | Để inference resize đúng |
| `cfg` | Toàn bộ config, để tái lập |
| `model_name`, `pretrained` | Để `registry.build_model` dựng lại đúng kiến trúc khi load |

Quy tắc lưu:

```
nếu val_acc > best_val_acc:
    best_val_acc = val_acc
    lưu best.pth
    log "epoch N: val_acc cải thiện X -> Y, đã lưu best.pth"
luôn lưu last.pth sau mỗi epoch
```

`class_names` và `img_size` nằm trong checkpoint là cách duy nhất chắc chắn để
`05_predict.py` không bị lệch so với lúc train. Xem
[`05-deployment.md`](05-deployment.md).

## 6. Early stopping — `early_stopping.py`

```python
class EarlyStopping:
    def __init__(self, patience: int = 7, mode: str = "max",
                 min_delta: float = 0.0) -> None: ...
    def step(self, value: float) -> bool
        """Trả về True nếu nên dừng."""
```

Theo `val_accuracy`, `patience = 7`.

**Mặc định `enabled: true` nhưng `stop: false`** — nghĩa là nó đếm và log
"validation không cải thiện N epoch liên tiếp" nhưng **không dừng** train. Lý
do: báo cáo cần biểu đồ đủ 25 epoch để thấy rõ đường validation đi ngang trong
khi train còn tăng — đó chính là hình ảnh của overfitting mà thầy muốn nhóm đọc
được. Dừng sớm thì biểu đồ cụt và khó nhận ra.

Đặt `training.early_stopping.stop: true` trong config nếu muốn dừng thật.

## 7. Điều kiện so sánh công bằng — checklist bắt buộc

Hai run chỉ được đem so sánh nếu **mọi** dòng dưới đây đúng:

- [ ] Cùng `split_manifest.csv` (so bằng SHA-256 của file, ghi vào `config.yaml` của run)
- [ ] Cùng `seed`
- [ ] Cùng `epochs`
- [ ] Cùng `batch_size`
- [ ] Cùng `img_size`
- [ ] Cùng `data.augment` (toàn bộ khối)
- [ ] Cùng `data.classes`

`04_compare.py` **phải kiểm tra checklist này và báo lỗi, không in bảng**, nếu
có dòng nào lệch. Bảng so sánh của hai run khác dữ liệu là bảng vô nghĩa, và
đây đúng là loại lỗi mà một bảng đẹp sẽ che mất.

`lr` và `pretrained` được phép khác — đó chính là biến ta đang so sánh.

## 8. `history.csv` và `metrics.py`

Một hàng mỗi epoch:

```
epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s
1,2.8412,0.2103,2.1877,0.3542,0.001,112.4
2,1.6233,0.4871,1.2044,0.6318,0.001,110.9
...
```

`epoch_time_s` cần cho cột "Thời gian train" của bảng so sánh.

`metrics.py` cung cấp `accuracy` và `macro_f1` dùng trong vòng lặp train, và
`first_epoch_reaching(history_path, "val_acc", 0.80)` để điền hàng "epoch đầu
tiên đạt val_acc ≥ 80%" của bảng so sánh — chỉ số đo tốc độ hội tụ. Phần còn
lại của `metrics.py` (classification report, accuracy tách theo nguồn) thuộc
[`04-evaluation.md`](04-evaluation.md) mục 3 và 4.

## 9. Resume khi Colab ngắt

Colab hay ngắt giữa run. `02_train.py` nhận `--resume
outputs/runs/<run_id>/last.pth`: nạp `state_dict`, `optimizer_state`, `epoch`,
và `best_val_acc` rồi train tiếp từ `epoch + 1`, ghi tiếp vào `history.csv` cũ
thay vì tạo run mới.

## Câu hỏi vấn đáp liên quan

| Câu hỏi | Lấy câu trả lời ở đâu |
|---|---|
| Epoch, batch size, learning rate là gì, nhóm chọn giá trị nào? | Mục 1 và mục 3 |
| Checkpoint là gì, lưu theo chỉ số nào? | Mục 5 |
| Mô hình tốt nhất ở epoch mấy? | `metrics.json`, hoặc key `epoch` trong `best.pth` |
| Overfitting là gì, nhận ra bằng cách nào? | Mục 1 và biểu đồ `curves.png` ở [04](04-evaluation.md) |
| Early stopping là gì, nhóm có dùng không? | Mục 6 |
| Vì sao cần `model.eval()` và `torch.no_grad()`? | Mục 2 |
| Làm sao đảm bảo hai mô hình được so sánh công bằng? | Mục 7 |
| Thời gian train mỗi mô hình? | Tổng cột `epoch_time_s` trong `history.csv` |
