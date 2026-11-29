"""Kiểm việc chia tập - những thứ sai ÂM THẦM và làm sai cả kết quả báo cáo.

Dùng một split_manifest.csv nhỏ sinh tạm, KHÔNG cần dataset thật, nên chạy
được trên máy chưa tải dữ liệu.

Spec: docs/specs/01-data-pipeline.md mục 7, docs/specs/07-conventions.md mục 8
"""

import pytest


@pytest.fixture
def fake_manifest(tmp_path):
    """Sinh manifest giả: 26 class x 3 nguồn, self_collected có 3 thành viên."""
    raise NotImplementedError


def test_no_image_in_two_splits(fake_manifest):
    """Không ảnh nào xuất hiện ở hai split."""
    raise NotImplementedError


def test_split_ratios_within_tolerance(fake_manifest):
    """Tỉ lệ 70/15/15 đúng trong sai số 1%."""
    raise NotImplementedError


def test_member_class_group_not_leaked(fake_manifest):
    """Mọi ảnh của cùng một (member, class) phải nằm CÙNG MỘT split.

    Ảnh chụp liên tiếp trong một burst gần giống nhau. Chia tách chúng giữa
    train và test là data leakage và làm test accuracy bị thổi phồng.
    """
    raise NotImplementedError


def test_every_split_has_all_classes(fake_manifest):
    """Mỗi split có đủ 26 class - nếu thiếu thì confusion matrix sẽ lệch."""
    raise NotImplementedError


def test_every_split_has_all_sources(fake_manifest):
    """Mỗi split có ảnh từ cả 3 nguồn.

    Nếu test set gần như toàn ảnh grassknoted thì metrics_by_source.csv mất
    ý nghĩa.
    """
    raise NotImplementedError


def test_split_is_reproducible(fake_manifest):
    """Chạy lại với cùng seed phải cho ra đúng cùng một manifest."""
    raise NotImplementedError
