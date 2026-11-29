"""Ma trận nhầm lẫn, danh sách cặp hay nhầm, và lưới ảnh dự đoán sai.

Spec: docs/specs/04-evaluation.md mục 2
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          class_names: list[str], out_path: Path,
                          run_id: str) -> Path:
    """Heatmap 26x26, normalize theo HÀNG.

    Yêu cầu:
      - normalize="true" để mỗi hàng cộng lại bằng 1, đọc được dù class không đều
      - annot số, fmt=".2f", cmap="Blues"
      - hai trục ghi đủ 26 nhãn chữ
      - figsize=(12, 10) để 26x26 ô vẫn đọc được trong báo cáo

    Cách đọc (sẽ bị hỏi):
      HÀNG = nhãn thật. CỘT = nhãn dự đoán.
      Đường chéo là dự đoán đúng.
      Ô (hàng i, cột j) ngoài đường chéo: ảnh thật là i nhưng mô hình đoán j.
      Một hàng nhạt đều: class đó mô hình gần như không nhận được.
    """
    raise NotImplementedError


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray,
                   class_names: list[str], n: int = 10) -> list[dict]:
    """n cặp (nhãn thật, dự đoán) sai nhiều nhất.

    Cột: true_class, pred_class, count, pct_of_true_class.

    Với ASL, các cặp dễ nhầm theo hình dạng tay: M/N/S/T (đều là nắm tay với
    ngón cái ở vị trí khác nhau), A/E/S, K/V, D/I/J, U/V/R. Nếu kết quả ra đúng
    những cặp này thì mô hình đang nhầm một cách HỢP LÝ, và đó là nội dung
    nhận xét tốt cho báo cáo.
    """
    raise NotImplementedError


def plot_error_grid(image_paths: list[Path], y_true: np.ndarray,
                    y_pred: np.ndarray, class_names: list[str],
                    out_path: Path, n: int = 16) -> Path:
    """Lưới n ảnh bị dự đoán sai, title mỗi ảnh ghi "thật X -> đoán Y"."""
    raise NotImplementedError
