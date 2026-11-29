# 05 — Deployment

**Mục tiêu.** Tải lại mô hình tốt nhất từ file và gọi predict trên một ảnh mới,
ra được tên class và độ tin cậy. Thầy nhấn mạnh phần này phải **chạy được lúc
demo trực tiếp**.

**Input.** `outputs/runs/<run_id>/best.pth` và một ảnh bất kỳ.

**Output.** `(class_name, confidence, top3)` in ra màn hình, và hiển thị ảnh
trong notebook.

**Ràng buộc.** Tiền xử lý lúc inference phải **trùng khít** lúc train.

**Tiêu chí hoàn thành.**
```powershell
python scripts/05_predict.py --ckpt outputs/runs/<run_id>/best.pth --image data/demo/K.jpg
```
in ra một dòng dạng `K  (0.973)` và không cảnh báo gì.

---

## 1. Cái bẫy lớn nhất của phần này

Lỗi phổ biến nhất khi deploy không phải là model sai, mà là **tiền xử lý lệch**.
Nếu lúc train ảnh được resize về 224 và normalize theo ImageNet mean/std, mà
lúc predict chỉ `resize + /255.0`, thì model vẫn chạy, vẫn trả về một chữ cái,
và chữ đó **sai** — không có thông báo lỗi nào. Đây là loại lỗi làm demo sụp
trước mặt thầy.

Hai quy tắc chống lại nó:

1. **Không viết lại transform ở đây.** Gọi `build_eval_tf(cfg)` từ
   `src/asl/data/transforms.py` — cùng một hàm mà val và test đã dùng.
2. **Đọc `class_names` và `img_size` từ checkpoint**, không hardcode và không
   `os.listdir()`. Checkpoint đã nhúng chúng, xem
   [`03-training.md`](03-training.md) mục 5.

## 2. `predict.py`

```python
def load_model_for_inference(ckpt_path: Path,
                             device: str | None = None
                             ) -> tuple[nn.Module, list[str], int]
    """Trả về (model ở chế độ eval, class_names, img_size)."""

def predict_image(model: nn.Module, image_path: Path,
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3
                  ) -> dict
    """Trả về {'class': str, 'confidence': float,
               'topk': list[tuple[str, float]]}"""

def predict_batch(model, image_paths: list[Path], ...) -> list[dict]
    """Predict nhiều ảnh một lượt, dùng cho notebook demo."""
```

`load_model_for_inference` làm đúng theo thứ tự:

1. `ckpt = torch.load(ckpt_path, map_location=device)`
2. Lấy `cfg`, `class_names`, `img_size`, `model_name`, `pretrained` từ `ckpt`
3. `model = registry.build_model(cfg)` — dựng lại **đúng** kiến trúc. Nếu lúc
   train là nhánh scratch mà lúc load lại dựng nhánh pretrain, `load_state_dict`
   sẽ báo lỗi key không khớp, nên bước này tự bảo vệ.
4. `model.load_state_dict(ckpt['state_dict'])`
5. `model.eval()` và `model.to(device)`
6. Log ra `run_id`, `epoch`, `val_acc` của checkpoint đã nạp — để lúc demo biết
   chắc mình đang chạy đúng mô hình nào.

`predict_image`:

1. `cv2.imread` → `cvtColor(BGR2RGB)`
2. `build_eval_tf(cfg)` áp lên ảnh
3. `unsqueeze(0)` thành batch 1
4. `with torch.no_grad(): logits = model(x)`
5. `probs = torch.softmax(logits, dim=1)` — **model trả logit, phải softmax ở
   đây** mới có xác suất đọc được
6. `topk` và map index về `class_names[i]`

## 3. `scripts/05_predict.py` — CLI

```
python scripts/05_predict.py --ckpt <path> --image <path>
python scripts/05_predict.py --ckpt <path> --dir data/demo --topk 3
```

In ra dạng bảng:

```
Checkpoint: resnet18_pretrained_20261129-1515  (epoch 18, val_acc 0.981)
Device: cuda

ảnh              dự đoán   độ tin cậy   top-3
----------------------------------------------------------------
A.jpg            A         0.991        A 0.991 | S 0.004 | E 0.002
K.jpg            K         0.973        K 0.973 | V 0.019 | U 0.004
M.jpg            N         0.512        N 0.512 | M 0.441 | S 0.031
```

Hàng cuối là ví dụ có ích: `M` bị đoán thành `N` với độ tin cậy chỉ 0.512. Độ
tin cậy thấp là tín hiệu mô hình đang do dự giữa hai class giống nhau — nên in
cả top-3 chứ không chỉ top-1.

## 4. Ảnh demo

`data/demo/` chứa 26 ảnh `A.jpg` … `Z.jpg` lấy từ bộ
[`shreyagodhani645/asl-hand-alphabet-dataset`](https://www.kaggle.com/datasets/shreyagodhani645/asl-hand-alphabet-dataset)
(26 ảnh, CC BY 4.0). Bộ này quá nhỏ để train nhưng là tập demo tốt vì nó **hoàn
toàn không nằm trong train/val/test** — mô hình chưa từng thấy ảnh nào trong đó.

Thêm vào đó, mỗi thành viên nên để sẵn 2–3 ảnh tự chụp **sau** khi đã chạy
`01_prepare_data.py` (tức là không nằm trong dataset), đặt trong
`data/demo/live/`. Demo trên ảnh tự chụp mới thuyết phục hơn nhiều.

## 5. `notebooks/03_deploy_demo.ipynb`

Đây là thứ mở ra lúc vấn đáp, nên phải gọn và chạy được từ đầu đến cuối không
lỗi. Các cell theo thứ tự:

1. Import và chọn `run_id` (một biến ở đầu, dễ đổi).
2. `load_model_for_inference` và in thông tin checkpoint.
3. Predict một ảnh, hiển thị ảnh kèm title `dự đoán: K (0.973)`.
4. Predict cả `data/demo/`, hiện lưới 26 ảnh với title màu xanh nếu đúng, đỏ
   nếu sai.
5. Predict `data/demo/live/` — ảnh tự chụp mới.
6. Một cell dùng webcam chụp ảnh ngay tại chỗ rồi predict. **Cell này để cuối
   cùng** và có thể bỏ nếu máy phòng thi không có webcam.

## 6. `app_gradio.py` — tuỳ chọn

Chỉ làm nếu còn thời gian. Một interface Gradio:

```python
def build_app(ckpt_path: Path) -> gr.Blocks
def main() -> None
```

- Input: `gr.Image(type='filepath')` cho phép upload hoặc dùng webcam.
- Output: `gr.Label(num_top_classes=3)` — Gradio tự vẽ bar chart xác suất.
- Thêm `gr.Examples` trỏ vào `data/demo/` để người xem click thử ngay.
- `demo.launch(share=True)` nếu chạy trên Colab.

Đây là phần "nếu có thời gian" trong tài liệu, không phải yêu cầu bắt buộc.

## 7. Checklist trước khi demo

- [ ] `05_predict.py` chạy được trên máy sẽ dùng để demo (không phải chỉ trên Colab)
- [ ] `best.pth` đã copy về máy đó, hoặc có mạng để tải
- [ ] `03_deploy_demo.ipynb` chạy lại từ đầu (Restart & Run All) không lỗi
- [ ] Có ít nhất 3 ảnh tự chụp mới, chưa từng nằm trong dataset
- [ ] Biết nói được `run_id` nào đang dùng, epoch mấy, val_acc bao nhiêu
- [ ] Đã thử predict một ảnh mà mô hình đoán **sai**, và giải thích được vì sao

Dòng cuối không phải tự hạ mình: biết trước mô hình sai ở đâu và giải thích
được thì tốt hơn nhiều so với bị thầy tìm ra trước.

## Câu hỏi vấn đáp liên quan

| Câu hỏi | Lấy câu trả lời ở đâu |
|---|---|
| Demo trực tiếp: tải mô hình đã lưu và predict ảnh mới | `notebooks/03_deploy_demo.ipynb` |
| Vì sao tiền xử lý lúc predict phải giống lúc train? | Mục 1 |
| Model trả về gì, logit hay xác suất? | Mục 2, bước 5 của `predict_image` |
| `class_names` lấy từ đâu, sao không hardcode? | Mục 1 quy tắc 2, và [03](03-training.md) mục 5 |
| Mô hình sai ở ảnh nào, vì sao? | Mục 7 dòng cuối, `figures/error_grid.png` |
