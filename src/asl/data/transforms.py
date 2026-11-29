"""Albumentations transform cho train và eval.

build_eval_tf() được dùng cho val, test VÀ inference - cùng một hàm. Không bao
giờ viết lại transform ở chỗ khác: lệch tiền xử lý là lỗi im lặng làm demo sai.

Spec: docs/specs/01-data-pipeline.md mục 8
"""

from __future__ import annotations

from asl.config import Config


def build_train_tf(cfg: Config):
    """Transform cho tập train, đọc toàn bộ tham số từ cfg.data.augment.

    Thứ tự: Rotate -> HorizontalFlip -> RandomBrightnessContrast
            -> HueSaturationValue -> ShiftScaleRotate
            -> Resize -> Normalize -> ToTensorV2

    KHÔNG dùng VerticalFlip: bàn tay lật dọc là tư thế không tồn tại trong ASL.
    HorizontalFlip còn treo (ảnh hưởng J và Z) - xem 09-open-decisions.md mục 3.
    """
    raise NotImplementedError


def build_eval_tf(cfg: Config):
    """Transform cho val, test và inference.

    Chỉ Resize -> Normalize -> ToTensorV2. Không augment.

    Val dùng để CHỌN epoch tốt nhất nên phải là thước đo ổn định; augment làm
    nó dao động ngẫu nhiên và ta sẽ chọn sai epoch. Test mô phỏng dữ liệu thật
    lúc triển khai; augment nó là tự lừa mình.
    """
    raise NotImplementedError
