"""Gộp mọi nguồn vào data/interim/merged/<class>/, giữ prefix nguồn.

Thứ tự thực tế là ingest -> merge -> clean, không phải ingest -> clean -> merge
như sơ đồ ở spec 00 vẽ. Lý do: lọc ảnh trùng phải nhìn thấy cả ba nguồn cùng
lúc. Lọc trước khi gộp thì một ảnh có mặt ở hai nguồn sẽ sống sót cả hai bản.

Spec: docs/specs/01-data-pipeline.md mục 6
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

from asl.config import Config
from asl.data._common import INDEX_NAME, link_or_copy, read_index, write_index

LOG = logging.getLogger(__name__)

#: Giữ tên cũ cho chỗ nào đã import, nhưng nguồn thật là _common.INDEX_NAME.
MERGED_INDEX = INDEX_NAME


def merge(cfg: Config) -> Path:
    """Copy (hoặc hardlink) mọi ảnh đã ingest vào một cây class duy nhất.

    Sau khi gộp, in ra stdout bảng số ảnh mỗi class TÁCH THEO NGUỒN - nhóm cần
    thấy ngay nếu một nguồn bị thiếu hẳn một class nào.

    Returns:
        Đường dẫn data/interim/merged.
    """
    interim = Path(cfg.paths.interim)
    stage = interim / "ingest"
    merged = interim / "merged"
    merged.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for src in cfg.data.sources:
        src_dir = stage / src.name
        index = src_dir / MERGED_INDEX
        if not index.is_file():
            LOG.warning("[%s] chưa ingest, bỏ qua", src.name)
            continue

        n = 0
        with index.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                old = Path(row["path"])
                out_dir = merged / row["class"]
                out_dir.mkdir(parents=True, exist_ok=True)
                new = out_dir / old.name
                link_or_copy(old, new)
                rows.append({
                    "path": str(new),
                    "src_path": row["src_path"],
                    "class": row["class"],
                    "source": src.name,
                    "member": row["member"],
                })
                n += 1
        LOG.info("[%s] gộp %d ảnh", src.name, n)

    write_index(merged / MERGED_INDEX, rows)
    LOG.info("gộp xong %d ảnh vào %s", len(rows), merged)
    print_counts(count_by_class_and_source(merged), cfg.data.classes)
    return merged


def count_by_class_and_source(root: Path) -> dict[tuple[str, str], int]:
    """Đếm ảnh theo (class, source), đọc từ bảng tra của cây đã gộp."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in read_index(root):
        counts[(row["class"], row["source"])] += 1
    return dict(counts)


def print_counts(counts: dict[tuple[str, str], int], classes: list[str]) -> None:
    """In bảng số ảnh mỗi class tách theo nguồn, kèm cảnh báo chỗ thiếu."""
    sources = sorted({s for _, s in counts})
    if not sources:
        LOG.warning("chưa có ảnh nào trong cây đã gộp")
        return

    width = max(12, max(len(s) for s in sources)) + 2
    header = "  class  " + "".join(f"{s:>{width}}" for s in sources) + f"{'tổng':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    missing: list[str] = []
    for c in classes:
        cells = [counts.get((c, s), 0) for s in sources]
        if any(n == 0 for n in cells):
            missing.append(c)
        print(f"  {c:<7}" + "".join(f"{n:>{width}}" for n in cells) + f"{sum(cells):>10}")

    totals = [sum(counts.get((c, s), 0) for c in classes) for s in sources]
    print("  " + "-" * (len(header) - 2))
    print(f"  {'tổng':<7}" + "".join(f"{n:>{width}}" for n in totals) + f"{sum(totals):>10}")

    if missing:
        LOG.warning("%d class thiếu ảnh từ ít nhất một nguồn: %s",
                    len(missing), " ".join(missing))
