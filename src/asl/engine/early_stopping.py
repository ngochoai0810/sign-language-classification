"""Theo dõi validation và (tuỳ chọn) dừng train khi không còn cải thiện.

Spec: docs/specs/03-training.md mục 6
"""

from __future__ import annotations


class EarlyStopping:
    """Đếm số epoch liên tiếp không cải thiện.

    Mặc định cfg.training.early_stopping có enabled=true nhưng stop=false:
    nó ĐẾM và LOG nhưng KHÔNG dừng train.

    Lý do: báo cáo cần biểu đồ đủ 25 epoch để thấy rõ đường validation đi ngang
    trong khi train còn tăng - đó chính là hình ảnh của overfitting mà thầy
    muốn nhóm đọc được. Dừng sớm thì biểu đồ cụt và khó nhận ra.
    """

    def __init__(self, patience: int = 7, mode: str = "max",
                 min_delta: float = 0.0) -> None:
        raise NotImplementedError

    def step(self, value: float) -> bool:
        """Trả về True nếu nên dừng (quá patience epoch không cải thiện)."""
        raise NotImplementedError

    @property
    def counter(self) -> int:
        """Số epoch liên tiếp không cải thiện, để log."""
        raise NotImplementedError
