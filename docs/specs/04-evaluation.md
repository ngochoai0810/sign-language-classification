# 04 — Đánh giá và so sánh

**Mục tiêu.** Sinh ra đúng những hình và bảng mà báo cáo cần, và một bảng so
sánh hai mô hình có thể dán thẳng vào bài.

**Input.** `outputs/runs/<run_id>/best.pth` và `data/processed/test/`.

**Output** (đặt trong `outputs/runs/<run_id>/`):

| File | Nội dung |
|---|---|
| `figures/curves.png` | 2 panel: loss và accuracy theo epoch, train vs val |
| `figures/confusion_matrix.png` | Ma trận nhầm lẫn 26×26, normalize theo hàng |
| `classification_report.txt` | Precision / recall / F1 từng class |
| `metrics.json` | Mọi số đo ở dạng máy đọc được |
| `metrics_by_source.csv` | Accuracy tách theo nguồn dữ liệu |
| `top_confusions.csv` | 10 cặp (nhãn thật, dự đoán) sai nhiều nhất |
| `figures/error_grid.png` | Lưới 16 ảnh bị dự đoán sai, kèm nhãn thật và dự đoán |

Và ở cấp dự án: `outputs/comparison.md` + `outputs/comparison.csv`.

**Ràng buộc.** Test set chạy **đúng một lần**, dùng `best.pth`. Không được xem
kết quả test rồi quay lại chỉnh hyperparameter — đó là việc của validation.

**Tiêu chí hoàn thành.** Mọi file trên tồn tại, `comparison.md` in ra bảng đầy
đủ 5 hàng, và `04_compare.py` từ chối in bảng nếu checklist công bằng ở
[`03-training.md`](03-training.md) mục 7 không đạt.

---

## 1. `curves.py` — biểu đồ loss và accuracy

Đọc `history.csv`, vẽ một figure hai panel cạnh nhau:

```
   ┌─── Loss ──────────────┐   ┌─── Accuracy ──────────┐
   │                       │   │              ___----  │
   │ \                     │   │        __--''         │
   │  \__                  │   │    _-''               │
   │     ''--__ train      │   │  _'      train        │
   │           ''---__     │   │ /                     │
   │  \                    │   │/   ____---- val       │
   │   ''----____ val      │   │  _'                   │
   └───────────────────────┘   └───────────────────────┘
        epoch                       epoch
```

Yêu cầu:
- Train nét liền, validation nét đứt — phân biệt được khi in đen trắng.
- Đánh dấu epoch tốt nhất bằng một đường dọc và một chú thích
  `best epoch = N (val_acc = X%)`.
- Trục x là epoch bắt đầu từ 1, không từ 0.
- Title ghi `run_id` để không lẫn hai hình của hai mô hình.

### Cách đọc, để trả lời vấn đáp

| Hình dạng | Kết luận |
|---|---|
| Hai đường accuracy đi lên cùng nhau, khoảng cách nhỏ | Học tốt, chưa overfit |
| Train accuracy tiếp tục tăng, val accuracy đi ngang hoặc giảm | **Overfitting** — khoảng cách giữa hai đường (generalization gap) là thước đo |
| Val loss giảm rồi tăng trở lại từ epoch N | Overfit bắt đầu từ epoch N; `best.pth` nên ở quanh đó |
| Cả hai đường đều thấp và phẳng | Underfitting — mạng quá nhỏ, lr quá nhỏ, hoặc dữ liệu có vấn đề |

Dự đoán cho đồ án này: nhánh **pretrain** sẽ đạt accuracy cao ngay 2–3 epoch
đầu rồi đi ngang; nhánh **scratch** leo chậm hơn và có thể chưa kịp bằng
pretrain trong 25 epoch. Đó là kết quả đúng và là điểm chính để nhận xét.

## 2. `confusion.py` — ma trận nhầm lẫn

Dùng `sklearn.metrics.confusion_matrix` rồi vẽ bằng `seaborn.heatmap`.

Yêu cầu:
- `normalize='true'` (chia theo hàng) để mỗi hàng cộng lại bằng 1 — đọc được dù
  các class không đều nhau.
- Annot số, định dạng `.2f`, `cmap='Blues'`.
- Hai trục ghi đủ 26 nhãn chữ, `xticklabels` xoay 0 độ (chữ đơn nên không cần
  xoay).
- Figure đủ lớn (`figsize=(12, 10)`) để 26×26 ô vẫn đọc được trong báo cáo.

### Cách đọc — sẽ bị hỏi

- **Hàng = nhãn thật.** Cột = nhãn dự đoán.
- **Đường chéo** là các dự đoán đúng. Đường chéo càng đậm đều càng tốt.
- Ô ngoài đường chéo tại `(hàng i, cột j)` nghĩa là: ảnh thật thuộc class `i`
  nhưng mô hình đoán là `j`. Ô đậm ngoài đường chéo chỉ ra đúng **cặp nào hay
  bị nhầm với nhau**.
- Một hàng nhạt đều nghĩa là class đó mô hình gần như không nhận được.

Với ASL, các cặp dễ nhầm theo hình dạng tay: **M / N / S / T** (đều là nắm tay
với ngón cái ở vị trí khác nhau), **A / E / S**, **K / V**, **D / I / J**,
**U / V / R**. Nếu `top_confusions.csv` cho ra đúng những cặp này thì mô hình
đang nhầm một cách *hợp lý*, và đó là nội dung nhận xét tốt.

`top_confusions.csv` có cột: `true_class, pred_class, count, pct_of_true_class`.

## 3. `classification_report.txt`

`sklearn.metrics.classification_report(y_true, y_pred, target_names=class_names,
digits=4)`, ghi nguyên văn ra file.

Ba chỉ số, giải thích để trả lời vấn đáp:

| Chỉ số | Công thức | Nghĩa thường |
|---|---|---|
| Precision | `TP / (TP + FP)` | Trong những ảnh mô hình bảo là "K", bao nhiêu phần trăm thật là K |
| Recall | `TP / (TP + FN)` | Trong những ảnh thật là "K", mô hình bắt được bao nhiêu phần trăm |
| F1 | trung bình điều hoà của hai cái trên | Một con số gộp, dùng khi cần xếp hạng class |

**Macro average** là trung bình không trọng số qua 26 class — mọi class quan
trọng như nhau. **Weighted average** có trọng số theo số ảnh. Chọn **macro F1**
làm chỉ số phụ chính cho bảng so sánh, vì các class ở đây cân bằng và ta không
muốn một class nhiều ảnh che lấp class ít ảnh.

## 4. `metrics_by_source.csv` — bảng giá trị nhất của báo cáo

Test accuracy tính **riêng** trên từng nguồn dữ liệu, dùng cột `source` của
`split_manifest.csv`:

| `source` | `n_test` | `accuracy` | `macro_f1` |
|---|---|---|---|
| `grassknoted` | ~1.950 | ? | ? |
| `asl_hg` | ~1.950 | ? | ? |
| `self_collected` | ~120 | ? | ? |
| `ALL` | ~4.020 | ? | ? |

Bảng này trả lời câu hỏi mà một con số accuracy tổng không trả lời được: **mô
hình có thật sự tổng quát hoá, hay chỉ học nền của `grassknoted`?**

Nếu accuracy trên `grassknoted` là 99% mà trên `self_collected` chỉ 60%, thì
mô hình đang học nền. Đó không phải thất bại của đồ án — đó là một phát hiện,
và việc nhóm đo được nó chứng minh phần tự thu thập dữ liệu có tác dụng thật.
Viết thẳng vào báo cáo kèm hướng cải thiện (thêm ảnh tự chụp, augment mạnh hơn,
hoặc tách nền bằng MediaPipe).

## 5. `metrics.json`

```json
{
  "run_id": "resnet18_scratch_20261129-1430",
  "model_name": "resnet18",
  "pretrained": false,
  "best_epoch": 21,
  "best_val_acc": 0.9412,
  "test_accuracy": 0.9377,
  "test_macro_f1": 0.9361,
  "test_weighted_f1": 0.9375,
  "n_params_total": 11188058,
  "n_params_trainable": 11188058,
  "train_time_s": 1483.2,
  "epochs_run": 25,
  "split_manifest_sha256": "a3f1...",
  "per_class_f1": { "A": 0.98, "B": 0.97, "...": 0.0 }
}
```

Đây là nguồn số liệu duy nhất cho bảng so sánh — `compare.py` chỉ đọc file này,
không tự tính lại.

## 6. `compare.py` — bảng so sánh hai mô hình

**Trước khi in bất cứ thứ gì**, kiểm checklist công bằng ở
[`03-training.md`](03-training.md) mục 7. Lệch một dòng thì raise lỗi và in ra
dòng nào lệch, giá trị mỗi bên là gì.

Bảng xuất ra `outputs/comparison.md`, đúng format đề bài yêu cầu:

| Chỉ số | Mô hình tự build (không pretrain) | Mô hình pretrain |
|---|---|---|
| Test accuracy (%) | | |
| F1-score trung bình (macro) | | |
| Số tham số | | |
| Epoch tốt nhất | | |
| Thời gian train | | |

Thêm 3 hàng nữa, vì chúng nói được nhiều hơn:

| Chỉ số | Mô hình tự build | Mô hình pretrain |
|---|---|---|
| Accuracy trên ảnh tự chụp (%) | | |
| Epoch đầu tiên đạt val_acc ≥ 80% | | |
| Generalization gap (train_acc − val_acc ở best epoch) | | |

"Epoch đầu tiên đạt 80%" đo **tốc độ hội tụ** — đây mới là chỗ pretrain thắng
rõ nhất, và chỉ xem accuracy cuối thì không thấy.

`outputs/comparison.csv` là cùng dữ liệu ở dạng bảng máy đọc được.

## 7. Nhận xét cần viết trong báo cáo

Không để trống phần này. Phải trả lời đủ:

1. **Mô hình nào tốt hơn, vì sao.** Pretrain thường hội tụ nhanh hơn và chính
   xác hơn khi dữ liệu ít, vì các lớp đầu đã học sẵn những đặc trưng chung
   (biên, góc, vân, hình khối) từ 1,2 triệu ảnh ImageNet. Nhánh scratch phải
   học lại những thứ đó từ 19.000 ảnh.
2. **Có overfit không, nhận ra bằng cách nào.** Chỉ vào `curves.png` và con số
   generalization gap, đừng chỉ nói chung.
3. **Class nào hay bị nhầm nhất và vì sao.** Dùng `top_confusions.csv`, giải
   thích theo hình dạng tay (M/N/S/T đều là nắm tay).
4. **Chênh lệch accuracy giữa các nguồn dữ liệu.** Dùng `metrics_by_source.csv`.
   Đây là phần nhận xét ghi điểm nhất.
5. **Hướng cải thiện.** Cụ thể, không chung chung: thêm ảnh tự chụp cho các
   class hay nhầm, augment mạnh hơn ở phần nền, tách nền bằng MediaPipe, hoặc
   train lâu hơn với scheduler khác.

## Câu hỏi vấn đáp liên quan

| Câu hỏi | Lấy câu trả lời ở đâu |
|---|---|
| Đọc ma trận nhầm lẫn: hàng, cột là gì? | Mục 2, "Cách đọc" |
| Class nào hay bị nhầm nhất? | `top_confusions.csv` |
| Đọc biểu đồ loss/accuracy: có overfit không? | Mục 1, "Cách đọc" + `curves.png` |
| Precision, recall, F1 khác nhau thế nào? | Mục 3 |
| Vì sao chọn macro F1 chứ không weighted? | Mục 3, đoạn cuối |
| Kết quả so sánh hai mô hình thế nào, vì sao? | `outputs/comparison.md` + mục 7.1 |
| Test accuracy là bao nhiêu? | `metrics.json` khoá `test_accuracy` |
| Vì sao test set chỉ được dùng một lần? | Phần "Ràng buộc" ở đầu file |
