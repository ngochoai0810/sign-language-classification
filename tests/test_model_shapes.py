"""Kiểm shape và số tham số của hai nhánh mô hình.

Spec: docs/specs/02-models.md, docs/specs/07-conventions.md mục 8
"""

import pytest


@pytest.mark.parametrize("pretrained", [False, True])
def test_forward_shape(pretrained):
    """Input (2, 3, 224, 224) -> output (2, 26) cho cả hai nhánh."""
    raise NotImplementedError


def test_scratch_param_count():
    """Nhánh tự viết có khoảng 11,1 - 11,3 triệu tham số.

    Lệch nhiều nghĩa là sai cấu trúc: kiểm lại số block mỗi stage ([2,2,2,2])
    và số channel ([64,128,256,512]).
    """
    raise NotImplementedError


def test_forward_with_smoke_img_size():
    """Forward không lỗi với img_size=96.

    AdaptiveAvgPool2d phải cho mạng chấp nhận nhiều kích thước input, vì
    smoke.yaml dùng 96x96 còn base.yaml dùng 224x224.
    """
    raise NotImplementedError


def test_scratch_does_not_import_torchvision_models():
    """resnet18_scratch.py KHÔNG được import torchvision.models.

    Đọc source của file và kiểm bằng ast. Đây là yêu cầu của đề bài.
    """
    raise NotImplementedError


def test_both_branches_same_param_count():
    """Hai nhánh cùng kiến trúc nên số tham số gần như y hệt.

    Một câu hỏi vấn đáp hay: khác biệt nằm hoàn toàn ở GIÁ TRỊ trọng số ban
    đầu, không ở số lượng.
    """
    raise NotImplementedError
