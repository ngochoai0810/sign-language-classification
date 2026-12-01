# 00 — Tổng quan hệ thống

> File này là điểm vào. Một người (hoặc một coding agent) đọc xong file này
> phải biết hệ thống gồm những gì, chạy theo thứ tự nào, và spec chi tiết của
> từng bước nằm ở đâu.

> **Quy ước đường dẫn, áp cho mọi spec.** Những đường dẫn viết dạng
> `data/raw/...`, `data/interim/...`, `data/processed/...` là **tên logic**.
> Chỗ thật nằm trong `cfg.paths`, hiện trỏ sang `D:/asl-data` — ngoài OneDrive,
> vì `processed/` chứa khoảng 27.000 file ảnh nhỏ mà OneDrive đồng bộ từng file
> nên sẽ treo, và ổ `C:` chỉ còn ~17 GB. Code **không bao giờ** viết các chuỗi
> đó trực tiếp; luôn đi qua `cfg.paths.*`. Xem
> [`07-conventions.md`](07-conventions.md) mục 2 và
> [`09-open-decisions.md`](09-open-decisions.md) mục 4.

## Mục tiêu

Xây dựng **hệ thống phân loại ngôn ngữ ký hiệu**: nhận một ảnh bàn tay đang
làm ký hiệu chữ cái ASL và trả về chữ cái tương ứng kèm độ tin cậy.

Đây là đồ án môn Deep Learning, nên hệ thống phải chứng minh được hai điều
song song:

1. **Năng lực kỹ thuật** — pipeline dữ liệu → train → đánh giá → deploy chạy
   được end-to-end.
2. **Mức độ hiểu** — mạng CNN được **tự viết lại** chứ không gọi sẵn từ thư
   viện, và kết quả được **so sánh** với một mô hình pretrain để thấy rõ ảnh
   hưởng của transfer learning.

## Bài toán

| Mục | Giá trị |
|---|---|
| Loại bài toán | Phân loại ảnh nhiều lớp (multi-class, single-label) |
| Số class | **26** |
| Tập nhãn | `A B C D E F G H I J K L M N O P Q R S T U V W X Y Z` |
| Đầu vào | Ảnh RGB, resize về `224 × 224` |
| Đầu ra | 1 trong 26 chữ cái + xác suất softmax |
| Metric chính | Test accuracy và macro F1-score |

Ba class `space` / `del` / `nothing` của bộ `grassknoted` **bị loại bỏ**. Lý do
và hệ quả: xem [`09-open-decisions.md`](09-open-decisions.md) mục 5.

## Hai mô hình được so sánh

Cùng một kiến trúc, **chỉ khác trọng số khởi tạo**. Đây là điểm cốt lõi của đồ
án: nếu đổi cả kiến trúc thì không thể kết luận chênh lệch đến từ pretrain.

| | Mô hình A — của nhóm | Mô hình B — đối chứng |
|---|---|---|
| Kiến trúc | ResNet-18 | ResNet-18 |
| Nguồn code | **Tự viết** bằng `nn.Module` | `torchvision.models.resnet18` |
| Trọng số đầu | Ngẫu nhiên (Kaiming normal) | Pretrain ImageNet (`IMAGENET1K_V1`) |
| Cách train | Train toàn bộ từ đầu | Fine-tune toàn bộ, lr nhỏ hơn |
| Config | `configs/resnet18_scratch.yaml` | `configs/resnet18_pretrained.yaml` |
| Mục đích | Chứng minh hiểu và tự xây được mạng | Mốc so sánh accuracy và tốc độ hội tụ |

Chi tiết kiến trúc: [`02-models.md`](02-models.md).

## Pipeline — 6 bước

```
  BƯỚC 0   THU THẬP                      scripts/00_capture_data.py
  webcam -> data/raw/self_collected/<class>/<member>_<idx>.jpg
  (2 bộ công khai tải tay về data/raw/public/*)              spec -> 01
                                |
                                v
  BƯỚC 1   CHUẨN BỊ                      scripts/01_prepare_data.py
  ingest (map class, subsample) -> clean (ảnh lỗi/trùng)
  -> merge -> split 70/15/15 + pre-resize
  ra: data/processed/{train,val,test}/<class>/
      data/interim/split_manifest.csv                        spec -> 01
                                |
                                v
  BƯỚC 2   TRAIN                         scripts/02_train.py --config <cfg>
  chạy 2 lần: scratch và pretrained
  ra: outputs/runs/<run_id>/{best.pth,last.pth,history.csv}
                                                         spec -> 02, 03
                                |
                                v
  BƯỚC 3   ĐÁNH GIÁ                      scripts/03_evaluate.py --run <id>
  test set, dùng best.pth, chạy MỘT lần
  ra: curves.png, confusion_matrix.png, classification_report.txt,
      metrics.json, metrics_by_source.csv, top_confusions.csv
                                                             spec -> 04
                                |
                                v
  BƯỚC 4   SO SÁNH                       scripts/04_compare.py --runs a,b
  ra: outputs/comparison.md + outputs/comparison.csv           spec -> 04
                                |
                                v
  BƯỚC 5   DEPLOY                        scripts/05_predict.py --ckpt --image
  load best.pth -> predict -> (tên class, độ tin cậy, top-3)
  + notebooks/03_deploy_demo.ipynb, src/asl/inference/app_gradio.py
                                                             spec -> 05
```

## Bảng module ↔ file ↔ spec

| Trách nhiệm | File | Spec |
|---|---|---|
| Đọc / merge / validate YAML, set seed | `src/asl/config.py` | [06](06-config-schema.md), [07](07-conventions.md) |
| Thu ảnh từ webcam | `src/asl/data/capture_webcam.py` | [01](01-data-pipeline.md) |
| Ingest adapter từng nguồn dữ liệu | `src/asl/data/sources.py` | [01](01-data-pipeline.md) |
| Loại ảnh lỗi và ảnh trùng | `src/asl/data/clean.py` | [01](01-data-pipeline.md) |
| Gộp các nguồn | `src/asl/data/merge.py` | [01](01-data-pipeline.md) |
| Chia train/val/test + pre-resize | `src/asl/data/split.py` | [01](01-data-pipeline.md) |
| Albumentations transform | `src/asl/data/transforms.py` | [01](01-data-pipeline.md) |
| Dataset + DataLoader | `src/asl/data/dataset.py` | [01](01-data-pipeline.md) |
| ResNet-18 tự viết | `src/asl/models/resnet18_scratch.py` | [02](02-models.md) |
| ResNet-18 pretrain | `src/asl/models/pretrained.py` | [02](02-models.md) |
| Chọn mô hình theo config | `src/asl/models/registry.py` | [02](02-models.md) |
| Training loop + validation loop | `src/asl/engine/trainer.py` | [03](03-training.md) |
| Lưu / nạp checkpoint (save_best_only) | `src/asl/engine/checkpoint.py` | [03](03-training.md) |
| Early stopping | `src/asl/engine/early_stopping.py` | [03](03-training.md) |
| Accuracy, macro-F1, per-class report | `src/asl/engine/metrics.py` | [03](03-training.md), [04](04-evaluation.md) |
| Biểu đồ loss / accuracy theo epoch | `src/asl/reporting/curves.py` | [04](04-evaluation.md) |
| Confusion matrix + cặp hay nhầm | `src/asl/reporting/confusion.py` | [04](04-evaluation.md) |
| Bảng so sánh 2 mô hình | `src/asl/reporting/compare.py` | [04](04-evaluation.md) |
| Predict một ảnh | `src/asl/inference/predict.py` | [05](05-deployment.md) |
| Giao diện demo Gradio (tuỳ chọn) | `src/asl/inference/app_gradio.py` | [05](05-deployment.md) |

Mọi file trong `scripts/` là **CLI mỏng**: chỉ parse tham số rồi gọi vào
`src/asl/`. Không chứa logic. Xem [`07-conventions.md`](07-conventions.md).

## Quy ước `run_id`

```
run_id = <model>_<init>_<YYYYMMDD-HHMM>
```

Ví dụ: `resnet18_scratch_20261129-1430`, `resnet18_pretrained_20261129-1515`.

Mỗi run có một folder riêng `outputs/runs/<run_id>/` chứa **mọi** thứ sinh ra
từ run đó, kể cả bản copy của config đã dùng. Nhờ vậy một run luôn tái lập
được mà không cần đoán hồi đó dùng tham số gì.

## Thứ tự thực hiện và phụ thuộc

| # | Việc | Phụ thuộc | Ước thời gian |
|---|---|---|---|
| 1 | Tải 2 bộ công khai về `D:/asl-data/raw/public/` (~2,2 GB) | — | 20–40 phút (mạng) |
| 2 | Mỗi thành viên chạy bước 0 chụp ảnh | — | 30 phút/người |
| 3 | Chạy bước 1 với `configs/smoke.yaml` | 1, 2 | 1 phút |
| 4 | Chạy bước 2–5 với `smoke.yaml` để kiểm pipeline | 3 | 3 phút |
| 5 | Chạy bước 1 với `base.yaml` (thật) | 1, 2, 4 | 5–10 phút |
| 6 | Chạy bước 2 cho **cả hai** config | 5 | ~25 phút × 2 |
| 7 | Chạy bước 3 cho cả hai run | 6 | 2 phút |
| 8 | Chạy bước 4 | 7 | tức thì |
| 9 | Chạy bước 5 + chuẩn bị demo | 6 | 15 phút |
| 10 | Viết báo cáo, học [`08-viva-qa.md`](08-viva-qa.md) | 8, 9 | — |

**Bước 4 là bắt buộc, không được bỏ.** Chạy toàn bộ pipeline ở chế độ smoke
trước khi tốn 50 phút cho hai run thật. Lý do: lỗi hay gặp (sai đường dẫn,
`class_names` lệch thứ tự, checkpoint không lưu, transform lúc predict khác lúc
train) đều lộ ra ở chế độ smoke trong 3 phút.

## Danh sách spec

| Spec | Nội dung |
|---|---|
| [`01-data-pipeline.md`](01-data-pipeline.md) | Nguồn dữ liệu, thu thập, làm sạch, gộp, chia tập, augmentation |
| [`02-models.md`](02-models.md) | Kiến trúc ResNet-18 tự viết và nhánh pretrain |
| [`03-training.md`](03-training.md) | Training loop, hyperparameter, checkpoint, điều kiện so sánh công bằng |
| [`04-evaluation.md`](04-evaluation.md) | Biểu đồ, confusion matrix, classification report, bảng so sánh |
| [`05-deployment.md`](05-deployment.md) | Load lại best model và predict ảnh mới |
| [`06-config-schema.md`](06-config-schema.md) | Mọi key YAML: kiểu, mặc định, ràng buộc |
| [`07-conventions.md`](07-conventions.md) | Quy ước code, logging, reproducibility |
| [`08-viva-qa.md`](08-viva-qa.md) | 11 câu hỏi vấn đáp và nơi lấy số liệu trả lời |
| [`09-open-decisions.md`](09-open-decisions.md) | Quyết định còn treo, cần chốt với thầy |

## Trạng thái

Toàn bộ `src/` và `scripts/` hiện là **stub** (`raise NotImplementedError`).
Bộ spec đã xong. Bước tiếp theo là cài đặt theo spec, lần lượt từ 01 đến 05.
