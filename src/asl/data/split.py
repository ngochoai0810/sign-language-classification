"""Chia merged thành train/val/test, pre-resize, ghi split_manifest.csv.

Đây là bước dễ sai nhất của cả pipeline. Đọc kỹ mục 7 của spec trước khi cài.

Spec: docs/specs/01-data-pipeline.md mục 7
"""

from __future__ import annotations

from pathlib import Path

from asl.config import Config


def parse_source_and_member(filename: str) -> tuple[str, str]:
    """Suy ra (source, member) từ tên file.

    pub1_A_000417.jpg -> ("grassknoted", "")
    self_K_000003.jpg -> ("self_collected", <đọc từ tên gốc>)
    """
    raise NotImplementedError


def stratified_split(items: list[dict], ratios: dict[str, float],
                     seed: int) -> list[dict]:
    """Chia theo CẶP (class, source), không phải chỉ theo class.

    Nếu chỉ stratify theo class thì test set có thể gần như toàn ảnh
    grassknoted (vì nó nhiều ảnh nhất), và metrics_by_source.csv mất ý nghĩa.

    Thêm nữa: mọi ảnh self_collected của cùng một (member, class) phải nằm
    CÙNG MỘT split. Ảnh chụp liên tiếp trong một burst gần giống nhau; chia
    tách chúng là data leakage và làm test accuracy bị thổi phồng.

    Dùng random.Random(seed) RIÊNG, không dùng global random.
    """
    raise NotImplementedError


def resize_and_write(src: Path, dst: Path, img_size: int) -> None:
    """Resize về img_size rồi ghi. Dùng cv2.INTER_AREA khi thu nhỏ.

    Pre-resize ở đây để mỗi epoch không phải decode và resize lại ~19.000 ảnh:
    tiết kiệm khoảng 30% thời gian train và tránh nghẽn CPU trên Colab.
    """
    raise NotImplementedError


def split(cfg: Config) -> Path:
    """Chia tập, pre-resize vào data/processed/, ghi manifest.

    split_manifest.csv có các cột:
        path, src_path, class, split, source, member

    Đây là BẰNG CHỨNG để trả lời câu hỏi vấn đáp "chia tập thế nào".

    Returns:
        Đường dẫn data/interim/split_manifest.csv.
    """
    raise NotImplementedError


def manifest_sha256(manifest_path: Path) -> str:
    """SHA-256 của manifest, ghi vào config.yaml của mỗi run.

    Dùng để kiểm điều kiện so sánh công bằng ở docs/specs/03-training.md mục 7.
    """
    raise NotImplementedError
