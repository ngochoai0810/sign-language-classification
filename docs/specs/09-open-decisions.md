# 09 — Quyết định còn treo

Những điều chưa chốt được, kèm ảnh hưởng cụ thể tới file nào. Cập nhật file này
khi có câu trả lời, và ghi ngày chốt.

---

## 1. Link GitHub code mô hình của thầy — **chưa có**

**Trạng thái.** Repo mà nhóm có là
[`Sannie03/Data_-tichhopAI`](https://github.com/Sannie03/Data_-tichhopAI), và nó
**chỉ chứa dữ liệu**: `data/asl_alphabet_train`, `data/asl_alphabet_test`,
`landmarks.csv`. Không có notebook hay script nào, không xác định được framework.
Tên folder khớp với bộ `grassknoted/asl-alphabet`, nên gần như chắc chắn đây là
bộ dữ liệu nền thầy dùng. Code ResNet/MobileNet nằm ở một repo khác mà nhóm
chưa có link.

**Ảnh hưởng.**
- `src/asl/models/resnet18_scratch.py` hiện được viết theo kiến trúc ResNet-18
  gốc (bài báo He et al.). Nếu lấy được code của thầy, phải **đối chiếu** và ghi
  lại khác biệt.
- Câu hỏi vấn đáp số 5 — "nhóm đã sửa gì so với code gốc" — **hiện không trả
  lời được**.

**Việc cần làm.** Xin link repo. Sau khi có, tạo một mục trong README hoặc một
file `docs/diff-vs-teacher-code.md` ghi rõ: kiến trúc của thầy dùng gì, nhóm
sửa gì, vì sao (ví dụ đổi `num_classes` từ 29 về 26, đổi `img_size`, đổi cách
khởi tạo).

---

## 2. Tỉ lệ chia train / val / test

**Trạng thái.** Spec dùng **70 / 15 / 15**. Đây là mức phổ biến và là lựa chọn
mặc định, **không phải con số thầy nói** — đoạn ghi âm ở chỗ này nghe không rõ.

**Ảnh hưởng.** `configs/base.yaml` khoá `data.split`. Đổi tỉ lệ thì phải chạy
lại `01_prepare_data.py` và **cả hai run train** — vì
[`03-training.md`](03-training.md) §7 yêu cầu hai run dùng cùng manifest.

**Việc cần làm.** Xác nhận lại với thầy **trước khi** chạy run thật. Đổi sau
khi đã train là mất 50 phút.

---

## 3. `HorizontalFlip` — có gộp tay trái và tay phải không?

**Trạng thái.** Mặc định `augment.horizontal_flip.p: 0.5`.

**Vấn đề.** Lật ngang biến tay phải thành tay trái. Nó hợp lệ nếu nhóm coi hai
tay là cùng một nhãn — hợp lý, vì người thuận tay trái cũng làm ký hiệu. Nhưng
các chữ có **hướng** như **J** và **Z** (vốn là ký hiệu có chuyển động theo một
chiều nhất định) có thể bị ảnh hưởng.

**Ảnh hưởng.** Chỉ một dòng config, không sửa code:
```yaml
data:
  augment:
    horizontal_flip:
      p: 0.0     # tắt
```

**Việc cần làm.** Hai lựa chọn, cả hai đều bảo vệ được:
- Giữ `p: 0.5`, và trong báo cáo ghi rõ lý do (gộp tay trái/phải, tăng gấp đôi
  đa dạng dữ liệu).
- Tắt, và ghi lý do (giữ nguyên hướng của J và Z).

Nếu còn thời gian thì chạy cả hai và so sánh — đó là một thí nghiệm nhỏ rất
đáng một đoạn trong báo cáo. Nhưng nhớ: hai run đem so sánh với nhau phải cùng
cấu hình augment, nên đây là một **cặp run riêng**, không trộn vào cặp
scratch-vs-pretrain.

---

## 4. Train ở đâu — Colab hay máy local?

**Trạng thái.** Spec giả định **Colab GPU (T4)**: `num_workers: 2`,
`batch_size: 32`, `amp: true`.

**Ảnh hưởng.**
- `configs/base.yaml`: `training.num_workers`, `training.batch_size`,
  `training.amp`
- Trên **Windows local**: `num_workers` thường phải đặt `0`, vì multiprocessing
  dùng `spawn` và hay lỗi với OpenCV.
- Không có GPU: 25 phút/run thành vài tiếng. Lúc đó phải giảm `img_size` xuống
  160 và `n_per_class` xuống 200 — nhưng làm vậy thì nhánh pretrain mất một
  phần lợi thế (lệch kích thước ImageNet).
- Trên Colab, `data/processed/` **không** nên đặt trên Google Drive: ghi hàng
  chục nghìn file nhỏ lên Drive rất chậm. Cache `data/raw/` trên Drive (chỉ vài
  file zip), rồi giải nén và chạy pipeline vào đĩa local của máy ảo.

**Việc cần làm.** Chốt sớm, vì nó quyết định `base.yaml` và cách tổ chức dữ liệu.

---

## 5. Bỏ 3 class `space` / `del` / `nothing` — đã chốt bỏ

**Trạng thái.** Tập nhãn là **26 chữ A–Z**.

**Lý do.** Đó là giao của mọi bộ dữ liệu, nên gộp nhiều nguồn được. `ASL-HG`
chỉ có A–Z và 0–9, không có 3 class kia. Và 26 ảnh demo trong
`data/demo/` cũng chỉ có A–Z.

**Nếu thầy muốn giữ `nothing`.** Class đó hữu ích thật — nó cho hệ thống biết
khi nào **không có bàn tay** trong khung, cần cho demo webcam. Nhưng:
- `ASL-HG` không có ảnh cho nó, nên nguồn duy nhất là `grassknoted` + nhóm tự
  chụp.
- Nhóm phải tự chụp thêm ~100 ảnh nền trống cho class đó.
- `data.classes` thành 27 phần tử, `num_classes` đổi theo, và phải chạy lại
  toàn bộ.

**Việc cần làm.** Chỉ mở lại nếu thầy yêu cầu.

---

## 6. `ASL-HG` có bản tách nền bằng MediaPipe — dùng bản nào?

**Trạng thái.** Spec dùng bản **raw** (ảnh gốc, chưa tách nền).

**Lý do.** Đề bài là phân loại ảnh bằng CNN. Dùng bản đã tách nền là đưa thêm
một bước tiền xử lý không có trong hai nguồn còn lại, nên hai nguồn sẽ không
còn so sánh được với nhau, và `metrics_by_source.csv` mất ý nghĩa.

**Nếu nhóm muốn thử.** Đây là một **thí nghiệm phụ** hay: train thêm một run
trên dữ liệu đã tách nền và xem accuracy trên ảnh tự chụp có cải thiện không.
Nó trả lời trực tiếp câu hỏi "mô hình có học nền không". Nhưng nó **không** nằm
trong cặp run so sánh chính, và cần ghi riêng trong báo cáo.

**Ảnh hưởng.** Thêm một mục trong `data.sources` với `root` trỏ vào folder bản
tách nền, và một config run riêng.

---

## 7. `ASL-HG` có tải được không — chưa xác minh

**Trạng thái.** Chưa biết dung lượng file trên Mendeley. Có thể là một zip rất
lớn, không tải từng phần được.

**Dự phòng đã chuẩn bị.**
[`American Hand Signs`](https://data.mendeley.com/datasets/37p5dgwsk4) —
17.600 ảnh 300×300, nền và ánh sáng đa dạng, nhẹ hơn nhiều. Adapter
`american_hand_signs` đã có trong spec [`01`](01-data-pipeline.md) §3, nên đổi
nguồn chỉ là đổi một mục trong `base.yaml`:

```yaml
    - name: american_hand_signs
      adapter: american_hand_signs
      root: data/raw/public/american_hand_signs
      prefix: pub2_
      n_per_class: 500
```

**Việc cần làm.** Thử tải `ASL-HG` **trước khi** bắt đầu cài đặt code, để biết
sớm.

---

## Ghi chép quyết định

Khi chốt được một mục, sửa ngay tại chỗ theo mẫu:

```
**ĐÃ CHỐT (2026-12-02):** <quyết định>. Nguồn: <thầy nói trong buổi nào / email>.
```

Đừng chỉ nhớ trong đầu — đến lúc viết báo cáo sẽ không ai nhớ vì sao chọn thế.
