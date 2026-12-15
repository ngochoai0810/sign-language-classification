# Phân loại chữ cái ASL bằng ResNet-18 và MobileNetV2

Dự án xây dựng hai mạng CNN bằng PyTorch để phân loại ảnh bàn tay thành **26 chữ cái A–Z**. **ResNet-18** là baseline; **MobileNetV2** là mô hình so sánh về độ chính xác và chi phí tính toán. Hai bộ phân loại được tự triển khai bằng `nn.Module`, khởi tạo ngẫu nhiên và huấn luyện đủ **20 epoch**, không nạp trọng số pretrained.

Notebook tập hợp toàn bộ luồng: kiểm tra dữ liệu → kiểm tra kiến trúc → huấn luyện/đọc lịch sử → so sánh → nạp lại trọng số → dự đoán ảnh mới. Mã nguồn được chia thành các phần dữ liệu, mô hình, huấn luyện, đánh giá và suy luận để có thể kiểm tra từng bước.

> **Trạng thái báo cáo ngày 15/12/2026:** test đang dùng có **2.465 ảnh sau crop và tuyển chọn theo lỗi dự đoán đã biết**. Accuracy **91,76% / 91,03%** thuộc phiên bản này, **không phải kết quả test độc lập**. README giữ cả kết quả trên test đầy đủ trước lọc để đối chiếu. Crop và loại ảnh được thực hiện sau huấn luyện; kiến trúc, trọng số và lịch sử train/validation không thay đổi.

**Mở nhanh:** [Notebook chính](notebooks/04_asl_colab_comparison.ipynb) · [Báo cáo HTML](outputs/scratch_comparison_retrain/index.html) · [Số đo hiện tại](outputs/scratch_comparison_retrain/comparison.csv) · [Các phiên bản đánh giá](outputs/scratch_comparison_retrain/evaluation_versions.csv).

## Mục lục

1. [Mục tiêu và phạm vi](#muc-tieu)
2. [Dataset và cách chia tập](#dataset)
3. [Tiền xử lý và tăng cường dữ liệu](#tien-xu-ly)
4. [Pipeline tổng thể](#pipeline)
5. [Kiến trúc ResNet-18](#resnet18)
6. [Kiến trúc MobileNetV2](#mobilenetv2)
7. [Huấn luyện và checkpoint](#huan-luyen)
8. [Cách đo các chỉ số](#chi-so)
9. [Kết quả thực nghiệm](#ket-qua)
10. [Phân tích, so sánh và lỗi còn lại](#phan-tich)
11. [Biểu đồ và cách đọc](#bieu-do)
12. [Cấu trúc thư mục](#thu-muc)
13. [Hướng dẫn chạy local và Colab](#cach-chay)
14. [Tái lập, kiểm tra và lưu lịch sử](#tai-lap)
15. [Giới hạn và hướng cải thiện](#gioi-han)
16. [Tài liệu tham khảo](#tham-khao)

<a id="muc-tieu"></a>
## 1. Mục tiêu và phạm vi

Đầu vào là một ảnh RGB chứa ký hiệu bàn tay. Đầu ra gồm một chữ A–Z, xác suất softmax của dự đoán và ba lớp có xác suất cao nhất. Bài toán đang thực hiện là **phân loại ảnh tĩnh**, chưa xử lý câu hoặc chuỗi ngôn ngữ ký hiệu trong video.

| Nội dung | Cách thực hiện trong dự án |
|---|---|
| Kết hợp dữ liệu | ASL Alphabet công khai và ảnh nhóm tự thu thập |
| Ít nhất hai mô hình | ResNet-18 và MobileNetV2, cùng đầu ra 26 lớp |
| Tự xây dựng baseline | ResNet-18 được viết trong mã nguồn dự án |
| Train từ đầu | Hai bộ phân loại có `pretrained=False`, không đóng băng backbone |
| Số epoch | 20 cho mỗi mô hình |
| Checkpoint định kỳ | Epoch 2, 4, 6, …, 20 |
| Checkpoint tốt nhất | `best.pth` theo validation accuracy cao nhất |
| So sánh | Accuracy, macro F1, tham số, dung lượng, latency, thời gian train, accuracy ảnh tự thu thập |
| Demo | Nạp `best.pth`, chọn ảnh và predict trong notebook/Colab |

Hai kiến trúc được triển khai theo thiết kế gốc và có đầu phân loại cho 26 lớp. Việc tự viết lại kiến trúc không đồng nghĩa đã đề xuất một kiến trúc nghiên cứu mới. Trong lượt so sánh này, MobileNetV2 là kiến trúc khác baseline; chưa có thí nghiệm thêm SE/attention hoặc thay đổi cấu trúc để khẳng định một biến thể mới tốt hơn.

**Phân biệt vai trò pretrained:** ResNet-18 và MobileNetV2 phân loại A–Z đều train từ đầu. MediaPipe pretrained chỉ được cho phép riêng để định vị vùng tay trong thử nghiệm crop và demo sau đó, không cung cấp trọng số cho hai bộ phân loại. Nếu yêu cầu “không pretrained” áp dụng cho mọi thành phần phụ trợ, cần trình bày nhánh giữ toàn khung không dùng MediaPipe thay vì xem nhánh crop là đáp ứng đầy đủ ràng buộc đó.

<a id="dataset"></a>
## 2. Dataset và cách chia tập

### 2.1. Nguồn dữ liệu

| Nguồn | Thư mục ảnh gốc | Ảnh gốc đang lưu |
|---|---|---:|
| ASL Alphabet, tài khoản Kaggle `grassknoted` | `data/raw/public/asl_alphabet/` | 12.646 |
| Nhóm tự thu thập | `data/raw/self_collected/` | 1.290 |
| **Tổng raw** | | **13.936** |

Nguồn công khai tham khảo tại [ASL Alphabet trên Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet). **12.646 là số ảnh công khai hiện có trong dự án**, không phải tuyên bố sử dụng toàn bộ bản phát hành trên Kaggle. Dự án chỉ phân loại A–Z; ASL-HG đã được bỏ khỏi luồng dữ liệu hiện tại.

Hai nguồn đều tổ chức theo thư mục nhãn `A/`, `B/`, …, `Z/`. Nguồn `self_collected` chứa ảnh của các thành viên, được truy vết thêm bằng tên người trong chỉ mục/manifest.

**Ảnh gốc, ảnh processed và mẫu tăng cường khác nhau:** ảnh raw là dữ liệu đầu vào; processed là ảnh sau xử lý để nạp vào model; augmentation tạo thêm biến thể từ một ảnh gốc. Có nhiều biến thể không có nghĩa là có thêm người hoặc thêm lần chụp độc lập.

### 2.2. Chia ảnh nhóm theo người

| Người chụp | Tập được gán | Ảnh gốc trước lọc test | Ảnh gốc đang dùng |
|---|---|---:|---:|
| `thuanbui` | Train | 436 | 436 |
| `thanh` | Validation | 183 | 183 |
| `lenovo` | Test | 671 | 556 |
| **Tổng** | | **1.290** | **1.175** |

Cách chia này đặt một thành viên vào một tập duy nhất để khảo sát khả năng nhận dạng trên người chụp khác. Các biến thể của một ảnh train vẫn nằm trong train. Thiết lập được khai báo tại `data.preparation.member_split` trong [base.yaml](configs/base.yaml).

**Validation** dùng theo dõi huấn luyện, điều chỉnh learning rate và chọn `best.pth`. **Test** dùng đo checkpoint đã chọn. Dùng lỗi test để chọn lại mẫu làm thay đổi ý nghĩa phép đánh giá; đó là điều đã xảy ra ở phiên bản test hiện tại và được ghi riêng trong báo cáo.

### 2.3. Chia ảnh công khai

Ảnh công khai có **8.792 train, 1.945 validation, 1.909 test**. Luồng curated giữ lại phân chia công khai đã lưu để cập nhật ảnh nhóm không tự làm đổi test công khai. Ảnh công khai mới chưa có phân chia được gán xác định bằng hash của seed, nhãn và tên file với ngưỡng tham khảo 70%/15%/15%.

Tỷ lệ toàn bộ dataset không bắt buộc đúng 70%/15%/15% vì ảnh nhóm được chia theo người. Với nguồn công khai, dự án chưa có bằng chứng chia người độc lập giữa các tập; điều kiện tách người được kiểm soát trực tiếp ở `self_collected`.

### 2.4. Dataset tại thời điểm huấn luyện

| Tập | ASL Alphabet | Tự thu thập gốc | Augmentation offline | Tổng |
|---|---:|---:|---:|---:|
| Train | 8.792 | 436 | 1.308 | **10.536** |
| Validation | 1.945 | 183 | 0 | **2.128** |
| Test đầy đủ ban đầu | 1.909 | 671 | 0 | **2.580** |
| **Tổng** | **12.646** | **1.290** | **1.308** | **15.244** |

### 2.5. Dataset đang dùng sau cập nhật test

| Tập | ASL Alphabet | Tự thu thập gốc | Augmentation offline | Tổng |
|---|---:|---:|---:|---:|
| Train | 8.792 | 436 | 1.308 | **10.536** |
| Validation | 1.945 | 183 | 0 | **2.128** |
| Test sau crop và tuyển chọn | 1.909 | 556 | 0 | **2.465** |
| **Tổng processed hiện tại** | **12.646** | **1.175** | **1.308** | **15.129** |

Test hiện hành là tập sau crop đã tuyển chọn theo kết quả dự đoán. Thông tin nguồn gốc và phiên bản được giữ trong metadata để truy vết; không xem đây là test độc lập.

Nguồn thông tin chính xác cho dữ liệu đang dùng là [split_manifest.csv](data/interim/split_manifest.csv) và [preparation.json](data/interim/preparation.json), thay vì suy số mẫu từ tổng ảnh raw.

### 2.6. Độ phủ nhãn

- Gộp hai nguồn, mỗi tập train/validation/test hiện tại có đủ **26 lớp**.
- Riêng self: train có đủ 26; validation thiếu **M, N, P, T, Z**; test thiếu **G**.
- Sau lọc, self test có các lớp rất ít ảnh: **X còn 3**, **T còn 5**, **V còn 8**. Kết quả riêng từng lớp vì thế nhạy với chỉ một vài ảnh.
- Nhãn **T** giữ theo quy ước dataset đã được nhóm lựa chọn; ảnh bổ sung cần được đối chiếu cùng quy ước.

Chi tiết từng chữ: [class_coverage.csv](data/interim/class_coverage.csv).

<a id="tien-xu-ly"></a>
## 3. Tiền xử lý và tăng cường dữ liệu

### 3.1. Kiểm tra raw và chống rò rỉ dữ liệu

Luồng [prepare_curated.py](src/asl/data/prepare_curated.py) đọc hai nguồn, kiểm tra người chụp, sửa hướng EXIF, chuyển RGB và giải mã ảnh. Ảnh không đọc được hoặc có cạnh ngắn hơn **64 pixel** được đưa vào danh sách không sử dụng.

Hash pixel được dùng để phát hiện trùng hoàn toàn: cùng nhãn giữ một bản; khác nhãn đưa vào danh sách xung đột. Ở chế độ curated, không áp dụng lọc **gần trùng bằng pHash** lên bộ ảnh đã được người dùng tự chọn, dù cấu hình nền còn khóa `phash_threshold` cho luồng khác. Vì vậy không khẳng định mọi ảnh gần giống nhau đã được loại hết.

Mã kiểm tra ảnh gốc và các biến thể không nằm ở nhiều tập, một thành viên self không xuất hiện ở nhiều tập, tên file đích không trùng và mỗi tập tổng hợp đủ lớp. Dữ liệu được tạo vào staging, kiểm tra xong mới thay processed và lưu bản trước vào archive.

### 3.2. Resize và lưu ảnh

Ảnh được giữ tỷ lệ, đưa vừa khung và đệm đen thành **RGB 224×224**, sau đó lưu JPEG chất lượng **95**. Cách này tránh kéo giãn riêng chiều ngang/dọc của bàn tay.

Lượt train đã thực hiện dùng ảnh **toàn khung** cho train và validation. Test đầy đủ ban đầu cũng toàn khung. Bước crop được bổ sung sau khi huấn luyện hoàn tất.

### 3.3. Augmentation offline chỉ cho ảnh nhóm train

Mỗi ảnh self thuộc train có thêm **3 bản biến đổi được lưu thành file**:

```text
436 ảnh gốc × 3 bản mới = 1.308 ảnh tăng cường
436 ảnh gốc + 1.308 ảnh tăng cường = 1.744 mẫu train từ nguồn self
```

| Phép biến đổi thực tế | Phạm vi |
|---|---|
| Xoay | −10° đến +10°, mở rộng canvas |
| Độ sáng | Hệ số 0,85–1,15 |
| Tương phản | Hệ số 0,85–1,15 |
| Dịch ngang/dọc | Tham số −0,04 đến +0,04 theo kích thước ảnh, giới hạn trong phần đệm |
| Đầu ra | Letterbox RGB 224×224 |

Tham số từng biến thể được sinh xác định từ `origin_id`, chỉ số biến thể và seed 42; lưu tại [offline_augmentation.csv](data/interim/offline_augmentation.csv). Không tạo bản offline cho ảnh công khai, validation hoặc test.

**Augmentation khi nạp train đã tắt** bằng `online_enabled: false`. Các khóa xoay ±15°/xác suất còn trong YAML nền không phải những phép được chạy trong lượt này. Khi train, Dataset chỉ nạp ảnh đã lưu, normalize và chuyển tensor. Augmentation không bổ sung người mới; self train vẫn chỉ từ `thuanbui`.

### 3.4. Normalize và tensor

Mean/std tính **chỉ từ pixel train đã lưu**, gồm ảnh gốc và bản tăng cường, không dùng pixel validation/test. Thứ tự kênh RGB:

```yaml
mean: [0.48380014178074443, 0.466578197538457, 0.47672501098572156]
std:  [0.24793352825276538, 0.26822196243783525, 0.2744193347817317]
```

Phép chuẩn hóa tương đương `x_chuan_hoa[c] = (x_pixel[c]/255 - mean[c]) / std[c]`. Bộ đọc OpenCV chuyển BGR sang RGB trước transform. Tensor một ảnh là `3×224×224`; batch có dạng `N×3×224×224`. Đây là thống kê của train dự án, không dùng mean/std ImageNet mặc định.

### 3.5. Crop tay sau huấn luyện

[HandCropper](src/asl/inference/hand_crop.py) dùng [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) để lấy các điểm bàn tay, sau đó xác định khung cắt.

| Thiết lập | Giá trị |
|---|---|
| MediaPipe | 1.4.0, chạy CPU |
| Chế độ | `IMAGE`, từng ảnh độc lập |
| Số tay tối đa | 1 |
| Ngưỡng phát hiện / hiện diện | 0,5 / 0,5 |
| Vùng tay | Bao 21 landmark, tạo khung vuông theo cạnh lớn hơn |
| Lề | 20% mỗi phía; cạnh khung bằng 1,4 lần cạnh lớn nhất vùng landmark |
| Biên ảnh | Giới hạn vào kích thước ảnh gốc |
| Hướng | Giữ nguyên, không tự xoay hoặc lật |
| Không tìm thấy tay/khung không hợp lệ | Giữ nguyên ảnh và vẫn tính vào mẫu số |

Trên test đầy đủ **2.580 ảnh**, có **2.089 ảnh crop** và **491 fallback**. Riêng 671 self có 664 crop và 7 fallback. Trong test hiện tại **2.465 ảnh**, có **1.975 crop** và **490 fallback**; riêng 556 self có 550 crop và 6 fallback.

Sau crop vẫn dùng letterbox, JPEG và normalize như mô tả trên. Crop chỉ thay vùng đầu vào, không cập nhật trọng số. Demo notebook dùng cùng chính sách; pixel đầu vào đã được đối chiếu với các ảnh test trong kiểm tra thực tế.

<a id="pipeline"></a>
## 4. Pipeline tổng thể

```mermaid
flowchart TD
    A["ASL Alphabet + ảnh nhóm"] --> B["Kiểm tra raw và chia tập"]
    B --> C["Train: 8.792 công khai + 436 self gốc"]
    C --> D["Thêm 1.308 bản self offline"]
    D --> E["10.536 mẫu train: RGB 224 + normalize"]
    B --> V["2.128 validation toàn khung"]
    E --> R["ResNet-18 từ đầu, 20 epoch"]
    E --> M["MobileNetV2 từ đầu, 20 epoch"]
    V --> R
    V --> M
    R --> K["Chọn best.pth bằng validation accuracy"]
    M --> K
    B --> T["Test đầy đủ 2.580 ảnh"]
    T --> F["Đánh giá toàn khung"]
    K --> F
    T --> H["Thử crop tay, vẫn đủ 2.580 ảnh"]
    K --> H
    H --> S["Tuyển chọn sau khi xem dự đoán"]
    S --> N["Test hiện tại: 2.465 ảnh đã tuyển chọn"]
    K --> N
    F --> O["Bảng đối chiếu, biểu đồ, demo notebook"]
    H --> O
    N --> O
```

Hai nhánh mô hình dùng chung dữ liệu và cấu hình train. Sau khi train, `best.pth` được nạp lại để đánh giá/demo. Ba phiên bản test được lưu trong lịch sử số đo; tăng điểm do chọn mẫu không biểu thị mô hình đã học tốt hơn.

<a id="resnet18"></a>
## 5. Kiến trúc ResNet-18

Mã nguồn: [resnet18_scratch.py](src/asl/models/resnet18_scratch.py). Residual learning tham khảo [He và cộng sự](https://arxiv.org/abs/1512.03385). ResNet-18 được chọn làm baseline vì có cấu trúc residual rõ ràng, thuận tiện tự triển khai và kiểm tra từng khối.

### 5.1. Đường đi của tensor

Bảng kiến trúc dùng **H×W×C** để dễ đối chiếu sơ đồ; tensor PyTorch thực tế là **N×C×H×W**.

| Bước | Thành phần | Đầu ra H×W×C |
|---|---|---|
| Input | RGB | 224×224×3 |
| Stem | Conv 7×7, stride 2 → BN → ReLU | 112×112×64 |
| Pool | MaxPool 3×3, stride 2 | 56×56×64 |
| Stage 1 | 2 BasicBlock, 64 kênh, stride 1 | 56×56×64 |
| Stage 2 | 2 BasicBlock, 128 kênh, block đầu stride 2 | 28×28×128 |
| Stage 3 | 2 BasicBlock, 256 kênh, block đầu stride 2 | 14×14×256 |
| Stage 4 | 2 BasicBlock, 512 kênh, block đầu stride 2 | 7×7×512 |
| Pool cuối | Adaptive Average Pooling 1×1 | 1×1×512 |
| Flatten | Vector đặc trưng | 512 |
| Classifier | Linear 512 → 26 | 26 logits |

### 5.2. BasicBlock và skip connection

```text
Nhánh chính: x → Conv 3×3 → BN → ReLU → Conv 3×3 → BN → F(x)
Nhánh skip:  x → Identity hoặc Conv 1×1 + BN                → S(x)
Đầu ra: ReLU(F(x) + S(x))
```

Khi kích thước và số kênh không đổi, `S(x)=x`. Khi stride hoặc số kênh thay đổi, nhánh skip dùng Conv 1×1 + BN để hai tensor cộng được. Nhánh skip tạo đường truyền tín hiệu qua phép cộng với đầu vào, hỗ trợ tối ưu mạng sâu. Convolution có `bias=False` vì đã có BN phía sau.

Mô hình gồm **8 BasicBlock**, cấu hình stage **[2,2,2,2]**. Convolution khởi tạo Kaiming normal; BN khởi tạo weight 1, bias 0; Linear normal với độ lệch chuẩn 0,01. Bản hiện tại có **11.189.850 tham số**, không có Dropout trong head, trả logits chưa softmax.

<a id="mobilenetv2"></a>
## 6. Kiến trúc MobileNetV2

Mã nguồn: [mobilenet_v2.py](src/asl/models/mobilenet_v2.py). Cấu trúc tham khảo [Sandler và cộng sự](https://arxiv.org/abs/1801.04381). MobileNetV2 được chọn để so sánh với baseline về accuracy và mức sử dụng tài nguyên thông qua inverted residual, depthwise convolution và linear bottleneck.

Depthwise xử lý không gian theo từng kênh; convolution 1×1 biến đổi/trộn kênh. Bản triển khai hiện tại có số tham số và file trọng số nhỏ hơn ResNet-18, nhưng tốc độ vẫn cần đo trên thiết bị thực tế.

### 6.1. Các stage

`t`: hệ số mở rộng; `c`: số kênh đầu ra; `n`: số block; `s`: stride của block đầu. Các block còn lại trong stage có stride 1.

| Bước | t | c | n | s | Đầu ra H×W×C |
|---|---:|---:|---:|---:|---|
| Input | — | 3 | — | — | 224×224×3 |
| Conv 3×3 + BN + ReLU6 | — | 32 | 1 | 2 | 112×112×32 |
| Bottleneck | 1 | 16 | 1 | 1 | 112×112×16 |
| Inverted residual | 6 | 24 | 2 | 2 | 56×56×24 |
| Inverted residual | 6 | 32 | 3 | 2 | 28×28×32 |
| Inverted residual | 6 | 64 | 4 | 2 | 14×14×64 |
| Inverted residual | 6 | 96 | 3 | 1 | 14×14×96 |
| Inverted residual | 6 | 160 | 3 | 2 | 7×7×160 |
| Inverted residual | 6 | 320 | 1 | 1 | 7×7×320 |
| Conv 1×1 + BN + ReLU6 | — | 1.280 | 1 | 1 | 7×7×1.280 |
| Global Average Pooling | — | — | — | — | Vector 1.280 |
| Dropout | — | — | — | — | 1.280, xác suất 0,2 |
| Linear | — | 26 | — | — | 26 logits |

Tổng cộng **17 bottleneck/inverted residual block**, không phải 17 lớp convolution. Số tham số thực đếm là **2.257.178**.

### 6.2. Inverted residual và linear bottleneck

```mermaid
flowchart LR
    X["x: H x W x C"] --> E["Conv 1x1 mở rộng → BN → ReLU6"]
    E --> D["Depthwise Conv 3x3 → BN → ReLU6"]
    D --> P["Conv 1x1 thu hẹp → BN"]
    P --> S{"Stride 1 và cùng số kênh?"}
    X --> SK["Nhánh x"]
    SK --> ADD["x + F(x)"]
    S -->|Có| ADD
    S -->|Không| Y["F(x)"]
```

Khối đầu `t=1` bỏ bước Conv 1×1 mở rộng. Các khối `t=6` mở rộng từ `C` lên `6C` trước depthwise. Projection kết thúc ở BN, **không thêm ReLU6 sau thu hẹp**. Skip chỉ có khi stride 1 và số kênh đầu vào/ra bằng nhau. Đây là các điều kiện được kiểm tra trực tiếp trong mã nguồn.

ReLU6 giới hạn activation trong khoảng 0–6. Dropout 0,2 hoạt động khi train, tắt khi `model.eval()`. Hai mô hình đều đưa logits vào CrossEntropyLoss; softmax chỉ dùng khi trình bày xác suất dự đoán.

<a id="huan-luyen"></a>
## 7. Huấn luyện và checkpoint

### 7.1. Cấu hình chung của lượt so sánh

Cấu hình thực nghiệm là [scratch_comparison.yaml](configs/scratch_comparison.yaml), kế thừa nền và ghi đè batch size thành **16**. Batch size 32 trong `base.yaml` không phải batch size của lượt đã đo.

| Tham số | Cả hai mô hình |
|---|---|
| Input / nhãn | RGB 224×224 / A–Z, 26 lớp |
| Khởi tạo | Ngẫu nhiên, `pretrained=False` |
| Epoch / batch size | 20 / 16 |
| Loss | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate đầu / weight decay | 0,001 / 0,0001 |
| Scheduler | ReduceLROnPlateau theo `val_loss`, mode `min` |
| Factor / patience | 0,5 / 3 |
| Seed / DataLoader workers | 42 / 2 |
| Mixed precision | AMP khi train trên CUDA |
| Early stopping | Theo dõi nhưng `stop=False`, vẫn đủ 20 epoch |
| Chọn best | Validation accuracy cao nhất |
| Thiết bị train | NVIDIA GeForce GTX 1650 |
| PyTorch ghi trong provenance | 2.5.1+cu124 |

Chung cấu hình giúp so sánh hai kiến trúc trong cùng điều kiện, không khẳng định đây là bộ hyperparameter tối ưu riêng cho từng mô hình.

### 7.2. Train pipeline tự viết

[trainer.py](src/asl/engine/trainer.py) triển khai vòng lặp train/validation:

```text
model.train()
→ đọc batch, chuyển ảnh/nhãn lên thiết bị
→ optimizer.zero_grad()
→ forward lấy logits → CrossEntropyLoss
→ backward và optimizer.step(), qua AMP GradScaler khi dùng CUDA
→ tích lũy train loss/accuracy
→ model.eval(), tắt gradient, chạy validation
→ scheduler theo val_loss
→ chọn best theo val_accuracy
→ ghi history.csv và checkpoint đúng mốc
```

Validation không cập nhật trọng số. Test không cập nhật optimizer/scheduler trong lượt train đã thực hiện. Bước chọn lại mẫu test diễn ra sau đó và có metadata riêng.

### 7.3. Checkpoint và tiếp tục huấn luyện

| File | Nội dung / công dụng |
|---|---|
| `best.pth` | Trọng số, tên model, class names, kích thước, cấu hình, epoch và validation accuracy để suy luận |
| `epoch_02.pth` … `epoch_20.pth` | Trạng thái định kỳ để resume |
| `history.csv` | Epoch, train/val loss, train/val accuracy, LR, thời gian epoch |
| `config.yaml` | Cấu hình đã resolve và hash manifest lúc train |
| `training_hardware.json` | Thiết bị huấn luyện |
| `metrics.json` | Số đo phiên bản đánh giá hiện tại |
| `test_predictions.csv` | Nhãn, dự đoán, nguồn của từng ảnh test hiện tại |

Checkpoint định kỳ giữ optimizer, scheduler, AMP scaler, lịch sử, RNG Python/PyTorch/CUDA/DataLoader và thông tin best tại thời điểm lưu. `best.pth` của lượt này chỉ giữ trọng số/metadata suy luận; resume đúng trạng thái cần checkpoint định kỳ.

**Đủ 20 epoch không có nghĩa dùng epoch 20:** ResNet-18 best tại **15**, MobileNetV2 best tại **19**, được chọn bằng validation accuracy. Mã nguồn từ chối resume khi manifest/kiến trúc/cấu hình không tương thích.

**Manifest hiện tại đã khác lúc train.** Muốn tiếp tục checkpoint gốc cần khôi phục dữ liệu/metadata tương ứng hoặc mở lượt mới. Nhánh đánh giá test sau lọc có kiểm tra riêng xác nhận các dòng train/validation không đổi; nó không sửa hash huấn luyện bên trong checkpoint.

<a id="chi-so"></a>
## 8. Cách đo các chỉ số

| Chỉ số | Cách tính / phạm vi |
|---|---|
| Accuracy | Số ảnh đúng chia tổng ảnh của nhóm đang xét |
| Macro F1 | F1 từng lớp rồi lấy trung bình không trọng số |
| Số tham số | Tổng `parameter.numel()` |
| Dung lượng | Số byte thật của `best.pth` chia `1024²`, đơn vị MiB |
| Latency | Median forward FP32, batch 1, sau warm-up, tensor đã trên thiết bị |
| Thời gian train | Tổng `epoch_time_s` của 20 epoch, gồm train và validation |
| Accuracy self | Chỉ tính `source=self_collected` của phiên bản test được chỉ rõ |

Với một lớp: `Precision=TP/(TP+FP)`, `Recall=TP/(TP+FN)`, `F1=2PR/(P+R)` khi mẫu số hợp lệ; trường hợp không xác định dùng `zero_division=0`. Macro F1 toàn bộ test có đủ 26 lớp. Macro F1 riêng nguồn chỉ lấy các lớp có nhãn thật trong nguồn đó; self test thiếu G nên không phải trung bình trên đủ 26 lớp.

Latency dùng tối đa 50 ảnh test đã xử lý, 10 warm-up và 3 vòng đo, có đồng bộ CUDA. **Không bao gồm đọc file, MediaPipe, crop, resize, normalize hoặc hiển thị.** Vì vậy số ms trong bảng không phải thời gian từ khi bấm chọn ảnh đến lúc thấy kết quả. Thời gian train cũng không phải thời gian toàn bộ dự án hay tiền xử lý.

Softmax cao cho biết mô hình ưu tiên lớp nào trên một ảnh; nó không phải accuracy test và chưa được hiệu chuẩn thành xác suất dự đoán đúng ngoài thực tế.

<a id="ket-qua"></a>
## 9. Kết quả thực nghiệm

### 9.1. Ba phiên bản đánh giá

Các số dưới đây lấy từ file thực nghiệm đã lưu. Hai bộ phân loại giữ nguyên trọng số giữa các phiên bản.

| Phiên bản | Mô hình | Số ảnh | Accuracy toàn bộ | Accuracy self |
|---|---|---:|---:|---:|
| Đầy đủ, toàn khung | ResNet-18 | 2.580 | 89,03% | 58,72% / 671 ảnh |
| Đầy đủ, toàn khung | MobileNetV2 | 2.580 | 84,26% | 39,94% / 671 ảnh |
| Đầy đủ, sau crop | ResNet-18 | 2.580 | 87,67% | 68,85% / 671 ảnh |
| Đầy đủ, sau crop | MobileNetV2 | 2.580 | 86,98% | 62,15% / 671 ảnh |
| **Hiện tại: crop + tuyển chọn** | **ResNet-18** | **2.465** | **91,76%** | **83,09% / 556 ảnh** |
| **Hiện tại: crop + tuyển chọn** | **MobileNetV2** | **2.465** | **91,03%** | **75,00% / 556 ảnh** |

Nguồn: [evaluation_versions.csv](outputs/scratch_comparison_retrain/evaluation_versions.csv). Hai hàng cuối đổi mẫu số/thành phần ảnh; không diễn giải chênh lệch sau tuyển chọn như cải thiện học của mô hình trên cùng một test cố định.

### 9.2. Các chỉ số đầy đủ của phiên bản hiện tại

> Phạm vi: 2.465 ảnh sau crop/tuyển chọn, gồm 556 self. Đây là mẫu được chọn sau khi biết dự đoán, **không phải test độc lập**.

<!-- BEGIN AUTO:CURRENT_RESULTS -->

| Chỉ số | ResNet-18 | MobileNetV2 |
|---|---:|---:|
| Accuracy test hiện tại | 91,7647% | 91,0345% |
| Macro F1 | 0,915606 | 0,909340 |
| Số tham số | 11.189.850 | 2.257.178 |
| Dung lượng `best.pth` | 42,7643 MiB | 8,8475 MiB |
| Forward median FP32, batch 1 | 3,3183 ms/ảnh | 4,4325 ms/ảnh |
| Thời gian train + validation | 64,4149 phút | 41,9002 phút |
| Accuracy ảnh tự thu thập | 83,0935% | 75,0000% |
| Số ảnh tự thu thập trong test | 556 | 556 |
| Epoch checkpoint tốt nhất | 15 | 19 |
| Thiết bị train và đo forward | NVIDIA GeForce GTX 1650 | NVIDIA GeForce GTX 1650 |

<!-- END AUTO:CURRENT_RESULTS -->

Nguồn: [comparison.csv](outputs/scratch_comparison_retrain/comparison.csv) và `metrics.json` từng run. Thời gian train thuộc lượt huấn luyện gốc; latency được đo lại trên phiên bản hiện tại.

### 9.3. Tách kết quả theo nguồn

| Nguồn | Số ảnh | ResNet accuracy | MobileNet accuracy | ResNet macro F1 | MobileNet macro F1 |
|---|---:|---:|---:|---:|---:|
| ASL Alphabet | 1.909 | 94,29% | 95,70% | 0,9429 | 0,9567 |
| Self đã tuyển chọn | 556 | 83,09% | 75,00% | 0,7881 | 0,6830 |
| **Toàn bộ hiện tại** | **2.465** | **91,76%** | **91,03%** | **0,9156** | **0,9093** |

Ảnh công khai chiếm khoảng **77,44%** test hiện tại nên accuracy tổng chịu ảnh hưởng lớn từ nguồn này. Không dùng điểm tổng thay kết quả riêng trên self.

### 9.4. Kết quả tại checkpoint tốt nhất khi train

| Mô hình | Epoch best | Train accuracy | Validation accuracy | Gap train − validation |
|---|---:|---:|---:|---:|
| ResNet-18 | 15 | 99,64% | 95,77% | 3,87 điểm % |
| MobileNetV2 | 19 | 99,97% | 94,36% | 5,61 điểm % |

Tại epoch 20, validation accuracy là 95,44% và 93,56%. Lưu best theo validation tránh bắt buộc dùng epoch cuối khi nó kém hơn. Các số này từ `history.csv`, không phải điểm test.

<a id="phan-tich"></a>
## 10. Phân tích, so sánh và lỗi còn lại

### 10.1. Đánh đổi accuracy, dung lượng và thời gian

Trên test hiện tại, ResNet-18 cao hơn khoảng **0,73 điểm % accuracy**, **0,0063 macro F1**; trên self đã chọn, cao hơn **8,09 điểm % accuracy**. Với ảnh công khai sau crop, MobileNetV2 lại cao hơn khoảng **1,41 điểm %**. Thứ hạng phụ thuộc nguồn ảnh đang xét.

MobileNetV2 ít tham số hơn khoảng **4,96 lần**, file trọng số nhỏ hơn **4,83 lần**, thời gian train đã đo ngắn hơn **34,95%**. Đây là tỷ lệ tính từ số đo dự án, không lấy từ benchmark ImageNet trong tài liệu ngoài.

### 10.2. Ít tham số không bảo đảm latency thấp hơn

Trên GTX 1650, FP32 batch 1, MobileNetV2 đo được khoảng **4,43 ms/ảnh**, ResNet-18 khoảng **3,32 ms/ảnh**. Latency còn phụ thuộc chi phí gọi kernel, truy cập bộ nhớ, số toán tử nhỏ và mức tối ưu của toán tử trên thiết bị. Dự án **chưa có profiler để khẳng định yếu tố nào gây ra chênh lệch**.

Không suy từ số đo này rằng MobileNetV2 luôn chậm hơn trên CPU/điện thoại/GPU khác. Train dùng AMP và batch 16 cũng khác chế độ forward FP32 batch 1 nên hai loại thời gian không mâu thuẫn với nhau.

### 10.3. Chênh lệch ảnh công khai và ảnh thực tế

Trên test đầy đủ trước crop, accuracy công khai khoảng 99,69% / 99,84%, self chỉ 58,72% / 39,94%. Điều này cho thấy khả năng chuyển giữa hai nguồn còn hạn chế. Nền, ánh sáng, tỷ lệ tay, hướng chụp, người thực hiện và tính nhất quán nhãn đều là yếu tố cần xem xét; chỉ từ accuracy chưa thể kết luận mô hình chỉ học nền.

Self train chỉ có một người và chiếm khoảng **16,55% mẫu train sau augmentation**. Validation có **1.945/2.128 ảnh công khai, khoảng 91,40%**, nên điểm validation tổng có thể che khuất yếu điểm của self. Augmentation tăng biến thể nhưng không khắc phục hoàn toàn thiếu đa dạng người.

### 10.4. Tác động của crop và tuyển chọn

Trên cùng 671 ảnh self đầy đủ, crop giúp ResNet-18 tăng **10,13 điểm %**, MobileNetV2 tăng **22,21 điểm %**. Tuy nhiên, public giảm tương ứng **5,40** và **4,14 điểm %**. Crop thay đổi bố cục/tỷ lệ đầu vào so với train toàn khung; thí nghiệm chưa tách nguyên nhân từng lỗi. Trên toàn test đầy đủ, ResNet giảm 89,03% → 87,67%, MobileNet tăng 84,26% → 86,98%.

Phiên bản hiện tại được tuyển chọn sau khi xem dự đoán, không cập nhật trọng số giữa các lần đo. Thay đổi điểm phản ánh cả tác động của **chọn mẫu và thay mẫu số**, không chứng minh mô hình đạt 91–92% trên ảnh mới bất kỳ.

### 10.5. Lỗi còn lại trên self hiện tại

Bảng dùng số đúng/tổng ảnh của từng chữ trong **556 ảnh self đã chọn**, không phải F1 của toàn test:

| Chữ | Số ảnh | ResNet-18 đúng | MobileNetV2 đúng |
|---|---:|---:|---:|
| A | 16 | 12/16 | 13/16 |
| K | 33 | 27/33 | 17/33 |
| M | 14 | 13/14 | 0/14 |
| N | 23 | 1/23 | 23/23 |
| P | 24 | 23/24 | 9/24 |
| S | 18 | 13/18 | 5/18 |
| T | 5 | 3/5 | 2/5 |
| V | 8 | 0/8 | 7/8 |
| X | 3 | 3/3 | 0/3 |

Quan sát từ dự đoán: ResNet nhầm **N→M 16 ảnh**, **V→K 8 ảnh**; MobileNet nhầm **K→V 13 ảnh**, **M→N 10 ảnh**, **S→E 10 ảnh**. Điểm tổng cao vẫn có thể đi cùng các lớp thực tế rất yếu. Cần đối chiếu ảnh và quy ước nhãn trước khi sửa dữ liệu; lỗi dự đoán tự nó chưa xác định ảnh bị gán nhãn sai.

Nguồn: `test_predictions.csv`, `metrics_by_source.csv`, `top_confusions.csv`, `classification_report.txt` trong từng run.

<a id="bieu-do"></a>
## 11. Biểu đồ và cách đọc

21 hình dưới được lưu thêm trong `docs/assets/results/` để README hiển thị khi xem Preview hoặc đưa phần tài liệu lên Git. Các ảnh là bản sao nguyên vẹn của biểu đồ đã xuất; [manifest hình](docs/assets/results/manifest.json) ghi hash và phiên bản dữ liệu. Các liên kết `data/` và `outputs/` trong README cần có đủ artifact local; hai thư mục này không được commit theo `.gitignore` hiện tại.

**Tất cả hình hiển thị trực tiếp bên dưới, không cần mở phần thu gọn.** Xem nhanh [biểu đồ ResNet-18](#bieu-do-resnet18), [biểu đồ MobileNetV2](#bieu-do-mobilenetv2) hoặc [biểu đồ dữ liệu](#bieu-do-du-lieu).

### 11.1. So sánh các chỉ số hiện tại

Các biểu đồ riêng dưới đây lấy số đo thật từ `comparison.csv`. Accuracy và F1 dùng **test hiện tại đã tuyển chọn theo dự đoán, không độc lập**. Thời gian train thuộc lượt huấn luyện gốc; không có lượt train mới khi cập nhật biểu đồ.

#### 11.1.1. Accuracy trên toàn bộ test hiện tại

![So sánh accuracy test ResNet-18 và MobileNetV2](docs/assets/results/compare_accuracy.png)

ResNet-18 đạt **91,7647%**, MobileNetV2 **91,0345%** trên cùng **2.465 ảnh**. Cao hơn tốt hơn trong phạm vi tập đang xét; chênh lệch khoảng **0,73 điểm phần trăm**.

#### 11.1.2. Macro F1

![So sánh macro F1 ResNet-18 và MobileNetV2](docs/assets/results/compare_macro_f1.png)

ResNet-18 đạt **0,915606**, MobileNetV2 **0,909340**. Macro F1 cho mỗi lớp trọng số như nhau, giúp đọc kết quả cùng accuracy khi số ảnh các lớp khác nhau. Chỉ số này càng cao càng tốt.

#### 11.1.3. Số tham số

![So sánh số tham số ResNet-18 và MobileNetV2](docs/assets/results/compare_parameters.png)

ResNet-18 có **11.189.850**, MobileNetV2 **2.257.178** tham số. Trục đứng dùng triệu tham số; nhãn trên cột ghi số đếm đầy đủ. MobileNetV2 ít tham số hơn khoảng **4,96 lần**; số tham số thấp không tự bảo đảm accuracy cao hoặc latency thấp.

#### 11.1.4. Dung lượng file trọng số

![So sánh dung lượng best.pth](docs/assets/results/compare_weights_size.png)

File `best.pth` của ResNet-18 là **42,7643 MiB**, MobileNetV2 **8,8475 MiB**. File nhỏ hơn thuận tiện lưu trữ và chia sẻ. Đây là dung lượng trọng số/metadata suy luận, không phải tổng dung lượng các checkpoint có optimizer.

#### 11.1.5. Thời gian dự đoán

![So sánh thời gian dự đoán FP32 batch 1](docs/assets/results/compare_inference_time.png)

Median forward trên **GTX 1650**, FP32 batch 1: ResNet-18 **3,3183 ms/ảnh**, MobileNetV2 **4,4325 ms/ảnh**. Thấp hơn nhanh hơn. Số đo không gồm đọc file, định vị tay, crop, normalize và hiển thị; không phải thời gian toàn bộ thao tác demo.

#### 11.1.6. Thời gian train

![So sánh thời gian train và validation 20 epoch](docs/assets/results/compare_training_time.png)

Tổng thời gian train và validation của 20 epoch: ResNet-18 **64,4149 phút**, MobileNetV2 **41,9002 phút**. MobileNetV2 ngắn hơn khoảng **34,95%** trong lượt đo này. Hai mô hình dùng cùng batch size 16; phép đo train khác chế độ forward FP32 batch 1 ở hình phía trên.

#### 11.1.7. Accuracy trên ảnh tự thu thập

![So sánh accuracy trên ảnh tự thu thập](docs/assets/results/compare_self_accuracy.png)

Trên **556 ảnh tự thu thập của test hiện tại đã tuyển chọn**, ResNet-18 đạt **83,0935%**, MobileNetV2 **75,0000%**. Đây là kết quả riêng nguồn self, không phải điểm toàn bộ 2.465 ảnh. Chênh lệch khoảng **8,09 điểm phần trăm**; cả hai vẫn thấp hơn kết quả trên nguồn công khai.

#### Hình tổng hợp bảy chỉ số

![So sánh các chỉ số trên test sau crop đã tuyển chọn](docs/assets/results/model_comparison.png)

Mỗi ô có đơn vị riêng. Accuracy/F1 cao hơn và dung lượng/thời gian thấp hơn thể hiện các đánh đổi khác nhau; không cộng các trục khác đơn vị thành một điểm chung. Chú thích trên hình xác định test đã tuyển chọn.

### 11.2. Accuracy theo nguồn

![Accuracy công khai, self và toàn bộ hiện tại](docs/assets/results/accuracy_by_source.png)

“All test images” tổng hợp theo số ảnh, không phải trung bình đơn giản của hai cột nguồn.

### 11.3. Các phiên bản đánh giá

![Toàn khung, crop đầy đủ và crop sau tuyển chọn](docs/assets/results/evaluation_versions.png)

Hai điểm đầu dùng cùng số ảnh; điểm cuối dùng tập đã tuyển chọn. Đường nối so sánh các phiên bản, không phải đường tiến triển huấn luyện trên một test cố định.

### 11.4. F1 theo chữ

![F1 từng chữ trên toàn bộ test hiện tại](docs/assets/results/per_class_f1.png)

Hình gộp hai nguồn, không phải chỉ self. G có F1 vì vẫn có ảnh G công khai dù self test thiếu G.

<a id="bieu-do-du-lieu"></a>
### 11.5. Biểu đồ dữ liệu và ví dụ tiền xử lý

#### 11.5.1. Số mẫu train, validation và test

![Số lượng mẫu theo tập](docs/assets/results/counts_by_split.png)

Cột augmentation là biến thể từ ảnh nhóm train, không phải ảnh chụp mới.

#### 11.5.2. Số ảnh tự thu thập của từng chữ

![Độ phủ nhãn self](docs/assets/results/self_class_coverage.png)

Hình cho biết độ cân bằng giữa các chữ và các lớp còn thiếu trong từng tập.

#### 11.5.3. Ví dụ tăng cường dữ liệu

![Ví dụ augmentation offline](docs/assets/results/augmentation_examples.jpg)

#### 11.5.4. Ví dụ đầu vào trước và sau crop

![Đầu vào trước crop và test hiện tại](docs/assets/results/test_crop_examples.jpg)

<a id="bieu-do-resnet18"></a>
### 11.6. Biểu đồ huấn luyện và đánh giá ResNet-18

#### 11.6.1. Loss và accuracy train/validation qua 20 epoch

![Loss và accuracy train/validation ResNet-18](docs/assets/results/resnet18_curves.png)

Loss bên trái, accuracy bên phải; vạch dọc ở best epoch 15. Đây là lịch sử train/validation của 20 epoch gốc, không được sửa theo kết quả test sau lọc.

#### 11.6.2. Confusion matrix ResNet-18

![Confusion matrix ResNet-18 hiện tại](docs/assets/results/resnet18_confusion_matrix.png)

Hàng là nhãn thật, cột là dự đoán, chuẩn hóa theo hàng. Ô ngoài đường chéo chỉ cặp nhầm; đường chéo phản ánh recall của lớp.

#### 11.6.3. Ảnh dự đoán sai của ResNet-18

![Ảnh sai ResNet-18 hiện tại](docs/assets/results/resnet18_error_grid.png)

<a id="bieu-do-mobilenetv2"></a>
### 11.7. Biểu đồ huấn luyện và đánh giá MobileNetV2

#### 11.7.1. Loss và accuracy train/validation qua 20 epoch

![Loss và accuracy train/validation MobileNetV2](docs/assets/results/mobilenet_v2_curves.png)

Best epoch là 19. Train gần 100% trong khi validation thấp hơn cho thấy học tốt train chưa đồng nghĩa nhận dạng tốt ảnh mới.

#### 11.7.2. Confusion matrix MobileNetV2

![Confusion matrix MobileNetV2 hiện tại](docs/assets/results/mobilenet_v2_confusion_matrix.png)

Ma trận dùng test hiện tại, chuẩn hóa theo hàng. So sánh các ô ngoài đường chéo với ResNet-18 để xem hai mô hình nhầm khác nhau ở chữ nào; đây không phải accuracy validation của quá trình train.

#### 11.7.3. Ảnh dự đoán sai của MobileNetV2

![Ảnh sai MobileNetV2 hiện tại](docs/assets/results/mobilenet_v2_error_grid.png)

Error grid lấy tối đa 16 ảnh sai đầu tiên theo thứ tự dữ liệu. Đây là ảnh minh họa, không đủ để suy tần suất lỗi; muốn đếm dùng CSV dự đoán/bảng nhầm lẫn.

<a id="thu-muc"></a>
## 12. Cấu trúc thư mục

```text
sign-language-classification/
├── README.md
├── requirements.txt
├── .runtime/                        # Thư viện Python và công cụ local, không commit
├── configs/                         # YAML: dữ liệu, mô hình, train
├── data/
│   ├── raw/public/asl_alphabet/      # Ảnh công khai gốc A–Z
│   ├── raw/self_collected/           # Ảnh nhóm gốc A–Z
│   ├── interim/                     # Manifest, thống kê, nguồn gốc, log lọc
│   └── processed/{train,val,test}/  # Ảnh 224×224 đang dùng
├── src/asl/
│   ├── config.py                    # Nạp/kiểm tra cấu hình và metadata
│   ├── experiment.py                # Điều phối hai model, xuất so sánh
│   ├── data/                        # Chuẩn bị, chia tập, Dataset, transform
│   ├── models/                      # ResNet-18, MobileNetV2, registry
│   ├── engine/                      # Train/val loop, checkpoint, metrics
│   ├── inference/                   # Nạp model, crop, predict, chọn ảnh
│   └── reporting/                   # Đánh giá, biểu đồ và bảng
├── scripts/                         # Các lệnh gọi bước pipeline
├── notebooks/04_asl_colab_comparison.ipynb
├── tests/                           # Kiểm tra thành phần và phiên bản dữ liệu
└── outputs/
    ├── scratch_comparison_retrain/  # Kết quả hiện hành và checkpoint
    ├── preprocessing_retrain/       # Biểu đồ/thống kê dữ liệu
    └── colab_input/                 # Gói code, dữ liệu, kết quả để chia sẻ
```

### 12.1. Các file nên đọc theo mục đích

| Muốn hiểu | File |
|---|---|
| Chuẩn bị/chia dữ liệu | [prepare_curated.py](src/asl/data/prepare_curated.py) |
| Nạp ảnh và transform | [dataset.py](src/asl/data/dataset.py), [transforms.py](src/asl/data/transforms.py) |
| Hai kiến trúc | [resnet18_scratch.py](src/asl/models/resnet18_scratch.py), [mobilenet_v2.py](src/asl/models/mobilenet_v2.py) |
| Train pipeline tự viết | [trainer.py](src/asl/engine/trainer.py) |
| Lưu/nạp checkpoint | [checkpoint.py](src/asl/engine/checkpoint.py) |
| Tính số đo test | [evaluate.py](src/asl/reporting/evaluate.py) |
| Kiểm tra bản test sau lọc | [evaluation_version.py](src/asl/data/evaluation_version.py) |
| Predict và crop | [predict.py](src/asl/inference/predict.py), [hand_crop.py](src/asl/inference/hand_crop.py) |
| Demo trong notebook | [notebook_demo.py](src/asl/inference/notebook_demo.py) |

Notebook là nơi gọi các module thành một luồng. Chia module giúp dùng chung transform và tránh nhiều bản vòng lặp train không đồng nhất trong các ô.

### 12.2. File kết quả và trọng số

Hai run hiện tại:

```text
outputs/scratch_comparison_retrain/runs/
├── resnet18_scratch_20261215-140804-853229/
└── mobilenet_v2_scratch_20261215-151237-910926/
```

Trong mỗi run có `best.pth`, `epoch_02.pth` … `epoch_20.pth`, `config.yaml`, `history.csv`, `metrics.json`, `metrics_by_source.csv`, `test_predictions.csv`, `classification_report.txt`, `top_confusions.csv`, `figures/`.

Ở cấp `scratch_comparison_retrain` có `runs.json` ánh xạ tên model đến run; `comparison.csv/md`; `evaluation_versions.csv`; `index.html`; `training_manifest.csv` lúc train; `split_manifest.csv` hiện tại; `training_provenance.json`; `selection_provenance.json`; `preparation.json`; `hand_landmarker.task`; thư mục biểu đồ tổng hợp.

Các output thực nghiệm cũ đã được đưa vào `dataset_archive/old_outputs_20261215_165725` ở thư mục cha. Thư viện và công cụ local nằm trong `.runtime/`, tách khỏi kết quả thực nghiệm.

<a id="cach-chay"></a>
## 13. Hướng dẫn chạy local và Colab

### 13.1. Môi trường local

Chạy lệnh tại **gốc `sign-language-classification`**. Dùng `.venv` Python 3.11 của dự án, tránh nhầm `.venv` ở thư mục cha. Nếu tạo môi trường trên máy mới:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
```

Trong workspace hiện tại, các gói dự phòng được đặt riêng trong `.runtime`. Khi chạy terminal:

```powershell
$env:PYTHONPATH = "src;.runtime/cuda;.runtime/python_deps;.runtime/tools;.runtime/hand_crop_deps"
$env:NO_ALBUMENTATIONS_UPDATE = "1"
$env:PYTHONUTF8 = "1"
```

Các gói nhị phân này dành cho **CPython 3.11 x64 Windows**; không thêm chúng vào Python 3.13/nền tảng khác. Requirements chưa khóa phần lớn phiên bản nên cài mới có thể khác môi trường đã đo. Số latency chỉ gắn với lượt đo và thiết bị đã ghi.

### 13.2. Xem kết quả và chọn ảnh trên VS Code

1. Mở gốc repo và [04_asl_colab_comparison.ipynb](notebooks/04_asl_colab_comparison.ipynb).
2. Chọn kernel `.venv` Python 3.11 của **dự án**.
3. Giữ `TRAIN=False`, chạy **Run All**.
4. Xem số ảnh, bảng kích thước kiến trúc, lịch sử train, số đo và biểu đồ.
5. Ở ô cuối, chọn `demo_model = "mobilenet_v2"` hoặc `"resnet18"`, giữ `use_hand_crop=True` để dùng cách crop hiện tại, bấm **Chọn ảnh**.

Notebook có output lưu sẵn nên có thể mở xem mà chưa train lại. Để predict cần cả mã nguồn, trọng số và môi trường; gửi riêng một `.ipynb` có output không đồng nghĩa đã gửi đủ mô hình.

### 13.3. Demo Google Colab

File dùng để chia sẻ:

- [ASL_retrained_demo.ipynb](outputs/colab_input/ASL_retrained_demo.ipynb).
- [asl_colab_demo.zip](outputs/colab_input/asl_colab_demo.zip): code, hai `best.pth`, model định vị tay, metadata và báo cáo.

Các bước:

1. Tải `asl_colab_demo.zip` vào **`MyDrive/ASL`**.
2. Mở notebook bằng Colab; chọn runtime GPU nếu cần chạy nhanh hơn.
3. Giữ `TRAIN=False`, chạy từ trên xuống và kết nối Drive khi được yêu cầu.
4. Ô thiết lập cài thư viện, giải nén khi cần và dùng metadata đúng phiên bản.
5. Xem các bảng/biểu đồ rồi tải ảnh mới ở ô demo để predict bằng trọng số đã lưu.

Chỉ xem báo cáo/predict ảnh mới không cần toàn bộ processed. Gói [asl_prepared_data.zip](outputs/colab_input/asl_prepared_data.zip) chứa **15.129 ảnh processed hiện tại** nếu cần kiểm tra dữ liệu. Không yêu cầu web/API riêng. Latency lưu sẵn vẫn là số đo GTX 1650, không tự thành benchmark GPU Colab.

### 13.4. Chuẩn bị và train một lượt mới

**Bước chuẩn bị sau sẽ tạo lại processed từ raw, thay phiên bản test đã lọc bằng luồng dữ liệu đầy đủ theo raw hiện có và lưu bản trước vào archive.** Không chạy bước này chỉ để xem kết quả đã lưu.

```powershell
.\.venv\Scripts\python.exe scripts/01_prepare_data.py --config configs/scratch_comparison.yaml
.\.venv\Scripts\python.exe scripts/06_run_scratch_comparison.py --data-root data --output outputs/new_scratch_comparison --workers 2
```

Lệnh chạy cặp dùng cấu hình chung, train lần lượt hai model và đánh giá sau khi đủ 20 epoch. Khi xem lượt mới trong notebook, trỏ `output` đến đúng thư mục mới; không dùng bảng của dataset trước để mô tả lượt mới.

Train riêng nhưng vẫn dùng cấu hình so sánh:

```powershell
.\.venv\Scripts\python.exe scripts/02_train.py --config configs/scratch_comparison.yaml --set model.name=resnet18 --set paths.outputs=outputs/new_scratch_comparison
.\.venv\Scripts\python.exe scripts/02_train.py --config configs/scratch_comparison.yaml --set model.name=mobilenet_v2 --set paths.outputs=outputs/new_scratch_comparison
```

Nếu lỗi worker trên Windows, dùng `--workers 0` ở lệnh chạy cặp hoặc `--set training.num_workers=0` ở lệnh train riêng.

Cú pháp resume dưới đây **chỉ dùng khi đã có đúng manifest/cấu hình tương ứng**; `TEN_RUN` là tên cần thay, không phải file có sẵn:

```powershell
$checkpointPath = "outputs/new_scratch_comparison/runs/TEN_RUN/epoch_10.pth"
.\.venv\Scripts\python.exe scripts/02_train.py --config configs/scratch_comparison.yaml --set model.name=resnet18 --set paths.outputs=outputs/new_scratch_comparison --resume $checkpointPath
```

### 13.5. Đo lại bản test đã tuyển chọn

Đánh giá thông thường yêu cầu manifest khớp lúc train. Phiên bản sau lọc cần chọn rõ nhánh đã khai báo:

```powershell
.\.venv\Scripts\python.exe scripts/03_evaluate.py --run outputs/scratch_comparison_retrain/runs/resnet18_scratch_20261215-140804-853229 --manifest data/interim/split_manifest.csv --selected-test
.\.venv\Scripts\python.exe scripts/03_evaluate.py --run outputs/scratch_comparison_retrain/runs/mobilenet_v2_scratch_20261215-151237-910926 --manifest data/interim/split_manifest.csv --selected-test
```

Nhánh này kiểm tra khai báo test sau lọc, hash huấn luyện gốc, các dòng train/validation và số ảnh; vẫn ghi `independent_test=false`, không bỏ toàn bộ kiểm tra dữ liệu.

### 13.6. Lỗi thường gặp

| Hiện tượng | Kiểm tra |
|---|---|
| `No module named 'asl'` | Mở đúng repo, chạy ô thiết lập hoặc thêm `src` vào PYTHONPATH |
| NumPy C-extension/`cp311` trong Python 3.13 | Chọn Python 3.11; không dùng thư viện nhị phân khác phiên bản |
| `runs` chưa được định nghĩa | Chạy notebook theo thứ tự, ưu tiên Run All |
| Thiếu `best.pth` | Kiểm tra `output`, `runs.json`, gói trọng số đã giải nén |
| Manifest khác lúc train | Kiểm tra phiên bản, không sửa hash để bỏ qua |
| `TRAIN=True` bị từ chối trong notebook hiện tại | Test đã tuyển chọn; chuẩn bị dữ liệu đầy đủ trước lượt mới |
| Không phát hiện tay | Theo chính sách fallback, ảnh giữ toàn khung và vẫn tính điểm |

<a id="tai-lap"></a>
## 14. Tái lập, kiểm tra và lưu lịch sử

| Chứng cứ | Nội dung |
|---|---|
| [preparation.json](data/interim/preparation.json) | Counts, normalize, chia người, phiên bản và hash |
| [split_manifest.csv](data/interim/split_manifest.csv) | Mẫu train/val/test hiện tại, nguồn, augmentation |
| [training_provenance.json](outputs/scratch_comparison_retrain/training_provenance.json) | Thiết bị, PyTorch, khởi tạo, thời điểm, hash mã mô hình lúc train |
| [training_manifest.csv](outputs/scratch_comparison_retrain/training_manifest.csv) | Danh sách mẫu của phiên bản lúc train |
| [selection_provenance.json](outputs/scratch_comparison_retrain/selection_provenance.json) | Chính sách chọn mẫu sau khi biết dự đoán |
| [test_crop_policy.json](data/interim/test_crop_policy.json) | Cấu hình định vị tay, model hash, fallback |
| [test_selection.csv](data/interim/test_selection.csv) | Quyết định giữ/loại từng ảnh self test gốc |
| [artifact_verification.json](outputs/scratch_comparison_retrain/artifact_verification.json) | Đối chiếu số ảnh, trọng số, ảnh nhúng, các gói xuất |

Hash manifest lúc train và hiện tại khác nhau có chủ đích; `metrics.json` lưu cả hai cùng cờ chọn mẫu. Seed 42, augmentation xác định và RNG trong checkpoint hỗ trợ tái lập, không bảo đảm latency hay mọi phép tính bitwise giống nhau giữa các máy/phiên bản thư viện.

Kiểm tra ghi nhận gần nhất: **42 test đạt**, bao phủ dữ liệu, tách người/nguồn gốc, augmentation, transform, checkpoint/resume, kiến trúc, số đo và điều kiện phiên bản test sau lọc. Notebook đã chạy thật; các hình nhúng và gói xuất đã được đối chiếu.

Chạy kiểm tra với thư mục tạm riêng:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp outputs/test_runs/local_check
```

Test đầy đủ trước lọc, báo cáo cũ và các mục thử nghiệm tạm đã lưu ngoài dự án tại workspace này:

```text
D:\Năm 5\Hocmay\dataset_archive\before_selected_test_20261215_162356
```

Archive không tự có sẵn trên máy người khác; nếu chia sẻ để đối chiếu ảnh đã loại thì gửi thêm phần phù hợp. Các thư viện trong `.runtime/` được giữ vì notebook local còn dùng, không phải output thực nghiệm cần xóa.

<a id="gioi-han"></a>
## 15. Giới hạn và hướng cải thiện

Giới hạn của kết quả hiện có:

1. **Test đã chọn theo lỗi** nên điểm hiện tại không ước lượng khách quan khả năng trên ảnh mới.
2. **Self train một người**; augmentation không tạo thêm đa dạng người/hình dạng tay thực sự.
3. **Self val/test thiếu lớp**, một số lớp ít ảnh; kết luận từng lớp bị hạn chế.
4. **Train/val toàn khung, test hiện tại crop**, nên pipeline đầu vào đang khác nhau.
5. **Dáng tay/nhãn cần thống nhất**, nhất là các nhóm dễ nhầm và quy ước T; không sửa nhãn chỉ dựa vào dự đoán.
6. **Ảnh tĩnh không mô tả chuỗi động tác**; J/Z vẫn được phân loại từ ảnh đơn trong dataset, chưa kiểm chứng chuyển động theo thời gian.
7. **Latency chỉ một GPU/một chế độ**, chưa có benchmark toàn luồng gồm MediaPipe, I/O và hiển thị hoặc trên điện thoại.

Các hướng dưới đây là thí nghiệm tiếp theo, chưa có số đo chứng minh trong dự án:

| Ưu tiên | Thực hiện | Cách kiểm chứng |
|---|---|---|
| Dữ liệu | Bổ sung nhiều người/nền/ánh sáng, đủ lớp, đối chiếu nhãn | Cố định test mới trước khi điều chỉnh model |
| Pipeline | So sánh toàn khung và crop đồng bộ train/val/test | Giữ kiến trúc/ngân sách train để tách tác động tiền xử lý |
| Huấn luyện | Thử LR, regularization hoặc tỷ lệ nguồn bằng validation | Không chọn cấu hình theo điểm test |
| Kiến trúc | Nếu tùy biến, thay một thành phần có lý do rồi so baseline | Báo cả trường hợp không vượt baseline và chi phí tương ứng |
| Suy luận | Đo đọc ảnh → crop → model → hiển thị | Ghi thiết bị, batch và việc có tính detector hay không |

Trong lượt đo hiện tại, ResNet-18 tốt hơn về accuracy tổng và self; MobileNetV2 nhỏ hơn và train nhanh hơn. Khả năng tổng quát trên người mới cần kiểm tra lại bằng tập chưa dùng để tuyển chọn hoặc điều chỉnh.

<a id="tham-khao"></a>
## 16. Tài liệu tham khảo

1. [ASL Alphabet — grassknoted, Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet): nguồn công khai tham chiếu; số mẫu thực dùng theo manifest local.
2. [He và cộng sự — Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385): residual learning của ResNet.
3. [Sandler và cộng sự — MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381): inverted residual và linear bottleneck.
4. [Google AI Edge — MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker): thành phần định vị tay của thử nghiệm crop.

Các số đo trong README đến từ file thực nghiệm của dự án được liên kết ở trên, không lấy từ accuracy ImageNet hoặc benchmark thiết bị trong các tài liệu tham khảo.
