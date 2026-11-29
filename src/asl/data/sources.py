"""Ingest adapter cho từng nguồn dữ liệu, map mọi nguồn về 26 class A-Z.

Thêm nguồn mới thường CHỈ cần thêm một mục trong base.yaml dùng adapter
`imagefolder`, không phải viết code.

Spec: docs/specs/01-data-pipeline.md mục 2 và 3
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from asl.config import Config


@dataclass
class IngestReport:
    """Kết quả ingest một nguồn. Ghi ra data/interim/ingest_report.csv."""

    source_name: str
    n_found: int = 0
    n_kept: int = 0
    n_skipped_unknown_class: int = 0
    n_skipped_unreadable: int = 0
    per_class_counts: dict[str, int] = field(default_factory=dict)


def ingest_grassknoted(src_root: Path, dst_root: Path,
                       cfg: Config, prefix: str,
                       n_per_class: int | None) -> IngestReport:
    """Bộ grassknoted/asl-alphabet (Kaggle), 29 class, 200x200.

    Bỏ 3 folder space/del/nothing. Subsample n_per_class THEO SEED.
    """
    raise NotImplementedError


def ingest_asl_hg(src_root: Path, dst_root: Path,
                  cfg: Config, prefix: str,
                  n_per_class: int | None) -> IngestReport:
    """Bộ ASL-HG (Mendeley), 36 class A-Z + 0-9, 10 tình nguyện viên.

    Bỏ 10 folder chữ số. Chuẩn hoá tên folder bằng name.upper().
    """
    raise NotImplementedError


def ingest_american_hand_signs(src_root: Path, dst_root: Path,
                               cfg: Config, prefix: str,
                               n_per_class: int | None) -> IngestReport:
    """Nguồn DỰ PHÒNG nếu ASL-HG tải không được.

    American Hand Signs (Mendeley), ~17.600 ảnh 300x300.
    Xem docs/specs/09-open-decisions.md mục 7.
    """
    raise NotImplementedError


def ingest_imagefolder(src_root: Path, dst_root: Path,
                       cfg: Config, prefix: str,
                       n_per_class: int | None) -> IngestReport:
    """Adapter chung cho mọi nguồn dạng <root>/<class_name>/*.{jpg,jpeg,png}."""
    raise NotImplementedError


ADAPTERS = {
    "grassknoted": ingest_grassknoted,
    "asl_hg": ingest_asl_hg,
    "american_hand_signs": ingest_american_hand_signs,
    "imagefolder": ingest_imagefolder,
}


def ingest_all(cfg: Config) -> list[IngestReport]:
    """Chạy adapter của mọi nguồn trong cfg.data.sources.

    Tên file sau ingest: <prefix><class>_<6 chữ số>.jpg
    Ví dụ: pub1_A_000417.jpg, self_K_000003.jpg

    Prefix phải giữ nguyên suốt pipeline để truy vết được nguồn của mỗi ảnh.
    """
    raise NotImplementedError
