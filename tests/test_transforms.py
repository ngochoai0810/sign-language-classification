"""Kiểm transform - lệch tiền xử lý là lỗi im lặng làm demo sai.

Spec: docs/specs/01-data-pipeline.md mục 8, docs/specs/07-conventions.md mục 8
"""

import pytest


@pytest.fixture
def dummy_image():
    """Ảnh RGB ngẫu nhiên 200x200x3, uint8."""
    raise NotImplementedError


def test_eval_tf_is_deterministic(dummy_image):
    """build_eval_tf cho ra ĐÚNG CÙNG tensor khi gọi 2 lần trên cùng ảnh.

    Nếu không thì val accuracy sẽ dao động ngẫu nhiên giữa các epoch và ta sẽ
    chọn sai checkpoint.
    """
    raise NotImplementedError


def test_train_tf_is_random(dummy_image):
    """build_train_tf cho ra tensor KHÁC NHAU giữa hai lần gọi."""
    raise NotImplementedError


def test_both_output_correct_shape(dummy_image):
    """Cả hai ra shape (3, img_size, img_size)."""
    raise NotImplementedError


def test_config_rejects_vertical_flip():
    """Thêm data.augment.vertical_flip vào config phải raise ConfigError.

    Bàn tay lật dọc là tư thế không tồn tại trong ASL. Config phải từ chối, chứ
    không âm thầm bỏ qua.
    """
    raise NotImplementedError
