"""Ingest adapter cho từng nguồn dữ liệu, map mọi nguồn về 26 class A-Z.

Thêm nguồn mới thường CHỈ cần thêm một mục trong base.yaml dùng adapter
`imagefolder`, không phải viết code.

Spec: docs/specs/01-data-pipeline.md mục 2 và 3
"""

from __future__ import annotations

import csv
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from asl.config import Config
from asl.data._common import (INDEX_NAME, class_dirs, iter_images, read_index,
                              link_or_copy, write_index)
from asl.data.clean import HashCache, select_diverse

LOG = logging.getLogger(__name__)

#: ASL-HG đặt tên file P<người>_<CHỮ>_<số>.jpg, ví dụ P10_A_901.jpg.
#: Mã người chụp phải đọc ra được: 10 tình nguyện viên, mỗi người 100 ảnh
#: mỗi class, và quy tắc chia tập ở mục 7 cần nó để không rải ảnh của cùng
#: một bàn tay khắp train/val/test.
ASL_HG_NAME = re.compile(r"^P(\d+)_([A-Za-z0-9]+)_(\d+)\.", re.IGNORECASE)

#: Ảnh nhóm tự chụp: <tên thành viên>_<số>.jpg
SELF_NAME = re.compile(r"^(.+?)_(\d+)\.", re.IGNORECASE)


@dataclass
class IngestReport:
    """Kết quả ingest một nguồn. Ghi ra data/interim/ingest_report.csv."""

    source_name: str
    n_found: int = 0
    n_kept: int = 0
    n_skipped_unknown_class: int = 0
    n_skipped_unreadable: int = 0
    per_class_counts: dict[str, int] = field(default_factory=dict)
    #: class -> số ảnh còn thiếu so với n_per_class, vì nguồn hết ảnh KHÁC
    #: nhau để lấy. Đây là trần thật của nguồn, phải ghi lại chứ không nhận
    #: thiếu trong im lặng.
    short_of_target: dict[str, int] = field(default_factory=dict)

    def log(self) -> None:
        LOG.info(
            "[%s] tìm thấy %d, giữ %d, bỏ %d (class ngoài danh sách), bỏ %d (không đọc được)",
            self.source_name, self.n_found, self.n_kept,
            self.n_skipped_unknown_class, self.n_skipped_unreadable,
        )
        if self.per_class_counts:
            counts = sorted(self.per_class_counts.values())
            LOG.info("  mỗi class: ít nhất %d, nhiều nhất %d, qua %d class",
                     counts[0], counts[-1], len(counts))
        if self.short_of_target:
            worst = sorted(self.short_of_target.items(),
                           key=lambda kv: -kv[1])[:5]
            LOG.warning(
                "  %d/%d class không đủ ảnh KHÁC nhau để đạt chỉ tiêu "
                "(thiếu nhiều nhất: %s) — đây là trần thật của nguồn",
                len(self.short_of_target), len(self.per_class_counts),
                ", ".join(f"{c} thiếu {n}" for c, n in worst))


def _emit(src: Path, cls: str, idx: int, prefix: str, dst_root: Path,
          member: str, index_rows: list[dict]) -> None:
    """Đưa một ảnh vào dst_root/<class>/ theo đúng quy ước đặt tên."""
    out_dir = dst_root / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}{cls}_{idx:06d}{src.suffix.lower()}"
    dst = out_dir / name
    link_or_copy(src, dst)
    index_rows.append({
        "path": str(dst),
        "src_path": str(src),
        "class": cls,
        "member": member,
    })


def _pick(files: list[Path], k: int, cfg: Config, rng: random.Random,
          member_of, per_member: bool, cache: HashCache) -> list[Path]:
    """Chọn k ảnh ĐA DẠNG, chia đều theo người chụp nếu biết người chụp.

    Vì sao không bốc ngẫu nhiên rồi để clean.py lọc sau: cả hai bộ công khai
    là khung hình liên tiếp của một lần quay. Đo trên dữ liệu đã tải, lấy
    ngẫu nhiên 300 ảnh một class rồi lọc trùng thì grassknoted còn ~52% và
    ASL-HG chỉ còn 15–33%. Bốc ngẫu nhiên nghĩa là vứt đi quá nửa công sức,
    và tệ hơn là làm lệch tỉ lệ giữa hai nguồn — thứ mà metrics_by_source.csv
    dựa vào để có nghĩa.

    Chọn đa dạng ngay từ đầu thì lấy đủ k ảnh thật sự khác nhau, hoặc lấy hết
    những gì nguồn có nếu trần của nó thấp hơn k.
    """
    thr = cfg.data.clean.phash_threshold

    if not (per_member and member_of is not None):
        return sorted(select_diverse(files, k, thr, cache=cache))

    buckets: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        buckets[member_of(f.name) or "?"].append(f)

    quota = max(1, k // len(buckets))
    chosen: list[Path] = []
    leftover: list[Path] = []
    for m in sorted(buckets):
        pool = buckets[m]
        rng.shuffle(pool)
        picked = select_diverse(pool, quota, thr, cache=cache)
        chosen.extend(picked)
        leftover.extend(p for p in pool if p not in set(picked))

    # Người nào hết ảnh khác nhau thì bù từ người khác. Đặt chosen trước để
    # greedy giữ chúng và chỉ nhận ảnh bù khác hẳn mọi ảnh đã chọn.
    if len(chosen) < k and leftover:
        chosen = select_diverse(chosen + leftover, k, thr, cache=cache)
    return sorted(chosen[:k])


def _generic_ingest(src_root: Path, dst_root: Path, cfg: Config, prefix: str,
                    n_per_class: int | None, source_name: str,
                    member_of=None, per_member: bool = False,
                    cache: HashCache | None = None) -> IngestReport:
    """Thân chung của mọi adapter dạng ImageFolder.

    Args:
        member_of: Hàm lấy mã người chụp từ tên file, None nếu nguồn không có.
        per_member: Khi subsample, lấy đều theo người thay vì bốc ngẫu nhiên
            cả đống — giữ cho mọi người chụp đều có mặt trong dữ liệu.
    """
    rep = IngestReport(source_name=source_name)
    cache = cache or HashCache(Path(cfg.paths.interim) / "hashcache.csv")
    rng = random.Random(cfg.project.seed)
    index_rows: list[dict] = []
    classes = set(cfg.data.classes)

    found_dirs = class_dirs(src_root)
    unknown = sorted(set(found_dirs) - classes)
    if unknown:
        LOG.info("[%s] bỏ %d folder ngoài danh sách 26 class: %s",
                 source_name, len(unknown), ", ".join(unknown))

    missing = sorted(classes - set(found_dirs))
    if missing:
        LOG.warning("[%s] thiếu %d/%d class: %s", source_name, len(missing),
                    len(classes), " ".join(missing))

    counter = 0
    existing_people = {Path(r["path"]).name: r.get("member", "")
                       for r in read_index(src_root)} if (src_root / "_index.csv").is_file() else {}
    for cls in sorted(classes):
        folder = found_dirs.get(cls)
        if folder is None:
            continue

        files = list(iter_images(folder))
        rep.n_found += len(files)

        if n_per_class is not None and len(files) > n_per_class:
            files = _pick(files, n_per_class, cfg, rng, member_of,
                          per_member, cache)
            short = n_per_class - len(files)
            if short > 0:
                rep.short_of_target[cls] = short

        for f in files:
            member = (existing_people.get(f.name) or member_of(f.name) or "") if member_of else ""
            counter += 1
            _emit(f, cls, counter, prefix, dst_root, member, index_rows)

        rep.per_class_counts[cls] = len(files)
        rep.n_kept += len(files)

    for cls in unknown:
        rep.n_skipped_unknown_class += len(list(iter_images(found_dirs[cls])))

    cache.save()
    write_index(dst_root / INDEX_NAME, index_rows)
    rep.log()
    return rep


def _member_asl_hg(name: str) -> str:
    m = ASL_HG_NAME.match(name)
    return f"P{m.group(1)}" if m else ""


def _member_self(name: str) -> str:
    m = SELF_NAME.match(name)
    return m.group(1) if m else ""


def ingest_grassknoted(src_root: Path, dst_root: Path,
                       cfg: Config, prefix: str,
                       n_per_class: int | None,
                       cache: HashCache | None = None) -> IngestReport:
    """Bộ grassknoted/asl-alphabet (Kaggle), 29 class, 200x200.

    Bỏ 3 folder space/del/nothing. Subsample n_per_class THEO SEED.
    Không đọc được người chụp: bộ này chỉ có 2 người và tên file không cho
    biết ai, nên cột member để rỗng.
    """
    return _generic_ingest(src_root, dst_root, cfg, prefix, n_per_class,
                           "grassknoted", cache=cache)


def ingest_asl_hg(src_root: Path, dst_root: Path,
                  cfg: Config, prefix: str,
                  n_per_class: int | None,
                  cache: HashCache | None = None) -> IngestReport:
    """Bộ ASL-HG (Mendeley), 36 class A-Z + 0-9, 10 tình nguyện viên.

    Bỏ 10 folder chữ số. Đọc P<n> ra cột member và subsample đều theo người.
    """
    return _generic_ingest(src_root, dst_root, cfg, prefix, n_per_class,
                           "asl_hg", member_of=_member_asl_hg,
                           per_member=True, cache=cache)


def ingest_american_hand_signs(src_root: Path, dst_root: Path,
                               cfg: Config, prefix: str,
                               n_per_class: int | None,
                               cache: HashCache | None = None) -> IngestReport:
    """Nguồn DỰ PHÒNG nếu ASL-HG tải không được.

    American Hand Signs (Mendeley), ~17.600 ảnh 300x300.
    Xem docs/specs/09-open-decisions.md mục 7.
    """
    return _generic_ingest(src_root, dst_root, cfg, prefix, n_per_class,
                           "american_hand_signs", cache=cache)


def ingest_imagefolder(src_root: Path, dst_root: Path,
                       cfg: Config, prefix: str,
                       n_per_class: int | None,
                       cache: HashCache | None = None) -> IngestReport:
    """Adapter chung cho mọi nguồn dạng <root>/<class_name>/*.{jpg,jpeg,png}.

    Ảnh nhóm tự chụp dùng adapter này; tên file <thành viên>_<số>.jpg nên đọc
    được người chụp, và quy tắc chia tập cần điều đó.
    """
    return _generic_ingest(src_root, dst_root, cfg, prefix, n_per_class,
                           "imagefolder", member_of=_member_self,
                           per_member=True, cache=cache)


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
    stage = Path(cfg.paths.interim) / "ingest"
    cache = HashCache(Path(cfg.paths.interim) / "hashcache.csv")

    reports: list[IngestReport] = []
    for src in cfg.data.sources:
        adapter = ADAPTERS.get(src.adapter)
        if adapter is None:
            raise ValueError(
                f"adapter không hợp lệ: {src.adapter!r}\n"
                f"  hợp lệ: {', '.join(sorted(ADAPTERS))}"
            )
        root = Path(src.root)
        if not root.is_dir():
            LOG.warning("[%s] bỏ qua, chưa có thư mục %s", src.name, root)
            reports.append(IngestReport(source_name=src.name))
            continue

        dst = stage / src.name
        dst.mkdir(parents=True, exist_ok=True)
        LOG.info("ingest %s từ %s", src.name, root)
        rep = adapter(root, dst, cfg, src.prefix, src.n_per_class,
                      cache=cache)
        rep.source_name = src.name
        reports.append(rep)

    cache.save()
    _write_report(Path(cfg.paths.interim) / "ingest_report.csv", reports,
                  cfg.data.classes)
    return reports


def _write_report(path: Path, reports: list[IngestReport],
                  classes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "n_found", "n_kept", "n_skipped_unknown_class",
                    "n_skipped_unreadable", *classes])
        for r in reports:
            w.writerow([r.source_name, r.n_found, r.n_kept,
                        r.n_skipped_unknown_class, r.n_skipped_unreadable,
                        *[r.per_class_counts.get(c, 0) for c in classes]])
    LOG.info("đã ghi %s", path)
