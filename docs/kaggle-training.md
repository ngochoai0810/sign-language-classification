# Train trên Kaggle

## Chuẩn bị

ResNet18 tự viết và torchvision ResNet18 với ImageNet V1. Hai nhánh dùng cùng manifest, mean/std RGB của tập train và augmentation. Chỉ learning rate và khởi tạo khác nhau.

Từ thư mục repo, tạo hai gói từ code đang làm việc và dữ liệu đã xử lý:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/prepare_kaggle.py
```

Kết quả trong `outputs/kaggle/`:

- `asl_training_code.zip`: source hiện tại, scripts và config; không đẩy code lên GitHub.
- `asl_prepared_data.zip`: manifest và 16.411 ảnh 144×144..
- `bundle_info.json`: số ảnh, SHA256 manifest và hai ZIP.

Tạo Kaggle Dataset ở chế độ Private, upload hai ZIP, rồi import notebook `notebooks/03_kaggle_train.ipynb`.


## Chạy

1. Kiểm tra GPU, giải nén code và cài thư viện phụ trợ.
2. Kiểm tra 11.488 train, 2.462 val, 2.461 test; tính mean/std, kiểm tra batch `(32, 3, 128, 128)`.
3. Chạy thử mỗi model một epoch với 64 ảnh train và 32 ảnh val.
4. Train scratch 25 epoch, rồi fine-tune ImageNet 25 epoch trên toàn bộ train/val.
5. Vẽ loss/accuracy, đánh giá từng best.pth trên tập test và tạo ZIP kết quả.

## Kết quả và resume

Mỗi run trong `/kaggle/working/outputs/runs/<run_id>/` chứa:

- `config.yaml`, `class_names.json`, `model_summary.txt`, `train.log`.
- `history.csv`: loss/accuracy train và validation, learning rate, thời gian từng epoch.
- `best.pth`: checkpoint có validation accuracy cao nhất.
- `last.pth`: epoch gần nhất, gồm optimizer, scheduler, AMP và trạng thái random cần để resume.

Notebook lưu thêm `training_curves.png`, `comparison.csv`, `test_metrics.json` và `/kaggle/working/asl_training_results.zip`. Tải ZIP sau khi chạy xong. Giữ cả thư mục run để resume, đặc biệt history.csv cạnh last.pth. Ví dụ sau khi chạy các cell khởi tạo:

```python
cfg = load_config(ROOT / 'configs/resnet18_scratch.yaml', {
    **PATHS, 'training.epochs': 25, 'training.num_workers': 2,
})
run = fit(cfg, resume=Path('/kaggle/working/outputs/runs/<run_id>/last.pth'))
```

Resume kiểm tra SHA256 manifest và cấu hình thí nghiệm. Có thể đổi vị trí lưu, số worker và tổng epoch; không đổi dữ liệu/model/hyperparameter. Khi dùng nhiều worker hoặc phần cứng khác, không đảm bảo kết quả trùng từng bit dù đã giữ seed.

## Chạy thử trên máy Windows

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/02_train.py --config configs/resnet18_scratch.yaml --set paths.interim=data/interim --set paths.processed=data/processed --set paths.outputs=outputs/smoke --set training.epochs=1 --set training.num_workers=0 --set training.cpu_threads=2 --set training.max_train_samples=64 --set training.max_val_samples=32
```

Đổi config thành `configs/resnet18_pretrained.yaml` để thử nhánh ImageNet. Cần Internet cho lần tải trọng số đầu tiên. Các giới hạn mẫu được lưu trong config của run; bỏ chúng khi train thật. Tập test không được dùng để chọn checkpoint.

Notebook có sẵn `02_train_compare.ipynb` và toàn bộ code thu thập, làm sạch, chuẩn bị dữ liệu giữ nguyên theo repo. Phần mô hình và huấn luyện dùng dữ liệu đã chuẩn bị qua DataLoader có sẵn; giới hạn số ảnh chạy thử chỉ được áp dụng trong module huấn luyện. Dùng `03_kaggle_train.ipynb` cho phần train trên Kaggle. Các script `03_evaluate.py`, `04_compare.py`, `05_predict.py` và các module reporting/inference riêng vẫn chưa triển khai; notebook Kaggle tự vẽ lịch sử và đánh giá test mà không phụ thuộc các script đó.

Tham khảo: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks), [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18), [PyTorch serialization](https://docs.pytorch.org/docs/stable/notes/serialization).
