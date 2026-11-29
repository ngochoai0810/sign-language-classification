# 08 — Chuẩn bị vấn đáp

Thầy sẽ hỏi về những gì nhóm **đã làm** và **đã hiểu**. **Mỗi thành viên** phải
tự trả lời được, không chia nhau mỗi người một phần.

File này không cho sẵn đáp án số liệu — nó chỉ ra **nơi lấy số liệu**, vì số
liệu chỉ có sau khi chạy xong, và vì một con số nhớ thuộc lòng mà không biết nó
từ đâu sẽ sụp ngay ở câu hỏi tiếp theo.

Cách dùng: sau khi chạy xong pipeline, mỗi người tự điền cột "Câu trả lời của
nhóm" vào một bản copy của file này rồi học.

---

## Bảng 11 câu hỏi

| # | Câu hỏi | Lấy ở đâu | Spec |
|---|---|---|---|
| 1 | Dữ liệu lấy từ đâu, bao nhiêu class, mỗi class bao nhiêu ảnh? Phần nào tự thu thập? | `data/interim/clean_report.csv`; bảng 1 và mục 3 của `01_eda.ipynb`; cột `source` trong `split_manifest.csv` | [01](01-data-pipeline.md) §2 |
| 2 | Chia train/val/test theo tỉ lệ nào, vì sao cần tập validation riêng? | `cfg.data.split`; bảng 6 của EDA | [01](01-data-pipeline.md) §7 |
| 3 | Dùng những phép augmentation nào, vì sao không augment tập test? | `cfg.data.augment`; ví dụ trực quan ở mục 5 của EDA | [01](01-data-pipeline.md) §8 |
| 4 | Giải thích kiến trúc ResNet: khối residual, skip connection | Sơ đồ và giải thích trong spec | [02](02-models.md) §1 |
| 5 | Nhóm đã sửa gì so với code gốc trong GitHub của thầy? | **Chưa trả lời được** — cần link repo của thầy | [09](09-open-decisions.md) §1 |
| 6 | Khác nhau giữa train từ đầu và dùng pretrain? Kết quả so sánh thế nào, vì sao? | `outputs/comparison.md`; nhận xét 7.1 | [02](02-models.md) §2, [04](04-evaluation.md) §7 |
| 7 | Epoch, batch size, learning rate là gì, nhóm chọn giá trị nào? | Bảng khái niệm và bảng hyperparameter | [03](03-training.md) §1, §3 |
| 8 | Checkpoint là gì, lưu theo chỉ số nào, mô hình tốt nhất ở epoch mấy? | `metrics.json` khoá `best_epoch`; key `epoch` trong `best.pth` | [03](03-training.md) §5 |
| 9 | Đọc biểu đồ loss/accuracy: có overfit không, nhận ra bằng cách nào? | `figures/curves.png`; bảng "Cách đọc" | [04](04-evaluation.md) §1 |
| 10 | Đọc ma trận nhầm lẫn: hàng, cột là gì, class nào hay bị nhầm nhất? | `figures/confusion_matrix.png`; `top_confusions.csv` | [04](04-evaluation.md) §2 |
| 11 | Demo trực tiếp: tải mô hình đã lưu và chạy predict trên một ảnh mới | `notebooks/03_deploy_demo.ipynb` | [05](05-deployment.md) §5, §7 |

---

## Bốn thứ phải giải thích được bằng lời, không đọc giấy

### 1. Skip connection giải quyết vấn đề gì

Mạng càng sâu thì gradient truyền ngược càng suy giảm, nên mạng conv thuần 34
lớp *thường* lại kém hơn mạng 18 lớp. ResNet cho mỗi khối học **phần dư**
`F(x)` rồi cộng lại đầu vào: đầu ra là `F(x) + x`.

Hai hệ quả:
- Nếu một khối không có gì hữu ích để học, nó chỉ cần đẩy `F(x) → 0` và tín
  hiệu `x` đi qua nguyên vẹn. Thêm lớp không bao giờ làm mạng tệ hơn.
- Gradient chảy **thẳng** qua nhánh skip về các lớp đầu, không bị nhân qua
  chuỗi dài các đạo hàm nhỏ.

Chi tiết và sơ đồ: [`02-models.md`](02-models.md) §1.

### 2. Vì sao pretrain thường tốt hơn khi dữ liệu ít

Các lớp conv đầu của một mạng học những đặc trưng **chung cho mọi ảnh**: biên,
góc, vân, chuyển sắc, hình khối. Trọng số ImageNet đã học những thứ đó từ 1,2
triệu ảnh. Nhánh pretrain chỉ cần điều chỉnh các lớp sau cho đúng bài toán bàn
tay.

Nhánh scratch phải học lại tất cả, từ đầu, từ ~19.000 ảnh. Nó làm được, nhưng
cần nhiều epoch hơn và dễ overfit hơn.

Đó là vì sao chỉ số **"epoch đầu tiên đạt val_acc ≥ 80%"** trong bảng so sánh
nói nhiều hơn accuracy cuối: nó đo đúng cái lợi thế của pretrain.

### 3. Vì sao tập validation phải riêng với test

Validation được **nhìn nhiều lần**: mỗi epoch ta xem nó để chọn checkpoint, và
nếu chỉnh hyperparameter thì ta lại xem nó nữa. Qua nhiều lần như vậy, các lựa
chọn của ta dần "khớp" với tập validation — con số trên nó không còn khách quan.

Test được nhìn **đúng một lần**, sau khi mọi quyết định đã chốt. Nó là mô phỏng
dữ liệu thật lúc triển khai. Dùng test để chọn epoch thì accuracy báo cáo là
con số tự khen mình.

### 4. Hệ thống có thật sự tổng quát hoá, hay chỉ học nền

Đây là câu hỏi nhóm nên **chủ động nêu ra** trước khi thầy hỏi.

`grassknoted` chỉ do 2 người chụp trên nền gần như không đổi. Nếu train riêng
trên nó, mô hình có thể đạt 99% mà vẫn sai trên ảnh webcam của nhóm, vì nó học
nền chứ không học hình bàn tay.

Nhóm đã làm hai việc để đối phó: gộp thêm `ASL-HG` (10 người, trong nhà và
ngoài trời) và tự chụp ảnh. Rồi **đo** kết quả tách theo nguồn trong
`metrics_by_source.csv`.

Nếu accuracy trên ảnh tự chụp thấp hơn hẳn trên `grassknoted` — nói thẳng con
số đó, cùng với lý do và hướng cải thiện. Đó là một phát hiện có giá trị, không
phải một thất bại. Việc đo được nó chính là lý do phần tự thu thập dữ liệu đáng
điểm.

---

## Những câu hỏi nên tự chuẩn bị thêm

Thầy có thể đi sâu hơn 11 câu trên. Mỗi câu dưới đây đã có câu trả lời trong
spec:

| Câu hỏi | Spec |
|---|---|
| Vì sao `bias=False` ở các lớp conv? | [02](02-models.md) §1 |
| `downsample` trong `BasicBlock` để làm gì? | [02](02-models.md) §1 |
| Kaiming initialization là gì, vì sao không dùng random thường? | [02](02-models.md) §1 |
| Vì sao không freeze backbone của nhánh pretrain? | [02](02-models.md) §2 |
| Vì sao cần `model.eval()` và `torch.no_grad()` khi validate? | [03](03-training.md) §2 |
| Model trả về logit hay xác suất? Softmax ở đâu? | [05](05-deployment.md) §2 |
| Làm sao biết không bị data leakage giữa train và test? | [01](01-data-pipeline.md) §7, `tests/test_split.py` |
| Vì sao không dùng `VerticalFlip`? | [01](01-data-pipeline.md) §8 |
| Macro F1 và weighted F1 khác nhau thế nào, nhóm chọn cái nào? | [04](04-evaluation.md) §3 |
| Làm sao đảm bảo hai mô hình được so sánh công bằng? | [03](03-training.md) §7 |
| Vì sao `class_names` phải nhúng trong checkpoint? | [05](05-deployment.md) §1 |
| Số tham số hai mô hình là bao nhiêu, vì sao gần như bằng nhau? | `model_summary.txt`; cùng kiến trúc nên cùng số tham số |

Câu cuối là một cái bẫy hay: hai mô hình **cùng kiến trúc** nên số tham số gần
như y hệt (chỉ chênh ở lớp `fc`, mà cũng không chênh vì cả hai đều `512 → 26`).
Khác biệt nằm hoàn toàn ở **giá trị** trọng số ban đầu, không ở số lượng. Trả
lời được câu này chứng minh nhóm hiểu bản chất của thí nghiệm.
