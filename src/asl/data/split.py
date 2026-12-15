"""Chia cây ảnh đã làm sạch và ghi manifest cho bước pre-resize."""

from __future__ import annotations

import csv
import logging
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import repeat
from os.path import relpath
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from asl.data._common import IMAGE_EXTS, read_index

if TYPE_CHECKING:
    from asl.config import Config

SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = ("path", "src_path", "class", "split", "source", "member")
LOG = logging.getLogger(__name__)


def relative_manifest_path(manifest: Path, image: Path) -> str:
    """Lưu đường dẫn theo thư mục manifest nếu hai file cùng ổ đĩa."""
    try:
        return Path(relpath(image, start=manifest.parent)).as_posix()
    except ValueError:
        # Windows không biểu diễn được đường dẫn tương đối giữa hai ổ đĩa.
        return image.as_posix()


def resolve_manifest_path(manifest: Path, value: str) -> Path:
    """Đọc đường dẫn tương đối theo thư mục manifest hoặc đường dẫn tuyệt đối cũ."""
    return (manifest.parent / value).resolve()


def stratified_split(items: list[dict], ratios: dict[str, float],
                     seed: int) -> list[dict]:
    """Cân đối theo lớp và nguồn, giữ nguyên người hoặc buổi quay trong một tập."""
    if (set(ratios) != set(SPLITS) or not all(0 < value < 1 for value in ratios.values())
            or abs(sum(ratios.values()) - 1) > 1e-6):
        raise ValueError("Tỷ lệ train, val, test phải dương và có tổng bằng 1.")
    if len({row["path"] for row in items}) != len(items):
        raise ValueError("Bảng ảnh có đường dẫn bị lặp.")
    if not items:
        return []

    groups = defaultdict(list)
    for row in sorted(items, key=lambda row: row["path"]):
        member = (row.get("member") or "").strip().casefold()
        session = (row.get("session") or "").strip().casefold()
        if member:
            key = (row["source"], "member", member)
        elif session:
            key = (row["source"], "session", session)
        else:
            key = (row["source"], "image", row["path"])
        groups[key].append(row)

    ordered_groups = list(groups.values())
    random.Random(seed).shuffle(ordered_groups)
    ordered_groups.sort(key=len, reverse=True)
    remaining = Counter(source for source, _, _ in groups)
    populations = Counter((row["class"], row["source"]) for row in items)
    source_sizes = Counter(row["source"] for row in items)

    expected = {name: len(items) * ratios[name] for name in SPLITS}
    targets = {name: int(expected[name]) for name in SPLITS}
    remainder = len(items) - sum(targets.values())
    by_fraction = sorted(SPLITS, key=lambda name: expected[name] - targets[name], reverse=True)
    for name in by_fraction[:remainder]:
        targets[name] += 1

    totals = Counter()
    source_counts = {name: Counter() for name in SPLITS}
    strata_counts = {name: Counter() for name in SPLITS}
    result = []
    for group in ordered_groups:
        source = group[0]["source"]
        size = len(group)
        strata = Counter((row["class"], row["source"]) for row in group)
        missing = [name for name in SPLITS if source_counts[name][source] == 0]
        candidates = missing if remaining[source] == len(missing) else SPLITS
        if size == 1:
            stratum = next(iter(strata))
            uncovered = [name for name in candidates if strata_counts[name][stratum] == 0]
            if uncovered and populations[stratum] >= len(SPLITS):
                candidates = uncovered
        fits = [name for name in candidates if totals[name] + size <= targets[name]]
        candidates = fits or candidates
        source_fits = [name for name in candidates
                       if source_counts[name][source] + size <= source_sizes[source] * ratios[name]]

        def cost(name: str) -> float:
            # Mức tăng sai lệch bình phương khi thêm cả nhóm vào tập này.
            overall = size * (2 * (totals[name] - targets[name]) + size) / len(items)
            source_target = source_sizes[source] * ratios[name]
            source_before = source_counts[name][source] - source_target
            by_source = size * (2 * source_before + size) / source_sizes[source]
            distribution = 0.0
            for stratum, count in strata.items():
                target = populations[stratum] * ratios[name]
                before = strata_counts[name][stratum] - target
                distribution += count * (2 * before + count) / populations[stratum]
            return overall + by_source + distribution

        name = min(source_fits or candidates, key=cost)
        result.extend({**row, "split": name} for row in group)
        totals[name] += size
        source_counts[name][source] += size
        strata_counts[name].update(strata)
        remaining[source] -= 1

    return sorted(result, key=lambda row: row["path"])


def resize_and_write(src: Path, dst: Path, img_size: int) -> None:
    """Giữ tỷ lệ, căn giữa trên nền đen và lưu ảnh RGB."""
    with Image.open(src) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    scale = img_size / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (img_size, img_size))
    offset = ((img_size - width) // 2, (img_size - height) // 2)
    canvas.paste(resized, offset, resized.getchannel("A"))

    image_format = Image.registered_extensions()[dst.suffix.lower()]
    options = {"quality": 95} if image_format == "JPEG" else {}
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=dst.parent, suffix=".tmp", delete=False)
    staging = Path(temporary.name)
    try:
        with temporary:
            canvas.save(temporary, format=image_format, **options)
        staging.replace(dst)
    finally:
        staging.unlink(missing_ok=True)


def resize_manifest(manifest: Path, processed_root: Path, img_size: int) -> int:
    """Tạo ảnh cho đúng các dòng đã chia, ghi theo cột path của manifest."""
    if type(img_size) is not int or img_size < 1:
        raise ValueError("data.pre_resize_size phải là số nguyên dương.")
    processed_root = processed_root.resolve()
    jobs = {}
    with manifest.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "src_path", "class", "split"} <= set(reader.fieldnames or ()):
            raise ValueError(f"Manifest thiếu cột bắt buộc: {manifest}")
        for row in reader:
            if row.get("is_augmented", "0") == "1":
                raise ValueError(
                    "Manifest có augmentation offline. Chạy lại bước chuẩn bị dữ liệu "
                    "đầy đủ để tạo đúng ảnh tăng cường, không dùng --resize-only."
                )
            src = resolve_manifest_path(manifest, row["src_path"])
            dst = resolve_manifest_path(manifest, row["path"])
            expected_parts = (row["split"], row["class"], dst.name)
            if (row["split"] not in SPLITS or not dst.is_relative_to(processed_root)
                    or dst.relative_to(processed_root).parts != expected_parts
                    or dst.suffix.lower() not in IMAGE_EXTS):
                raise ValueError(f"Đường dẫn ảnh đầu ra không hợp lệ: {dst}")
            if src.is_relative_to(processed_root) or dst in jobs:
                raise ValueError(f"Đường dẫn ảnh trùng hoặc ghi đè nguồn: {dst}")
            if not src.is_file():
                raise FileNotFoundError(f"Không tìm thấy ảnh nguồn: {src}")
            jobs[dst] = src
    if not jobs:
        raise ValueError(f"Manifest đang rỗng: {manifest}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(resize_and_write, jobs.values(), jobs, repeat(img_size))
        for done, _ in enumerate(results, start=1):
            if done % 2000 == 0:
                LOG.info("Đã lưu %d/%d ảnh", done, len(jobs))
    return len(jobs)


def split(cfg: Config, merged_root: Path | None = None) -> Path:
    """Ghi manifest chia tập từ cây ảnh đã làm sạch; src_path trỏ tới ảnh đầu vào."""
    interim = Path(cfg.paths.interim).resolve()
    processed = Path(cfg.paths.processed).resolve()
    root = Path(merged_root).resolve() if merged_root is not None else interim / "merged"
    rows = read_index(root)
    if not rows:
        raise ValueError(f"Bảng ảnh trong {root} đang rỗng.")

    classes = set(cfg.data.classes)
    for row in rows:
        label = row["class"]
        if label not in classes or not row["source"]:
            raise ValueError(f"Nhãn hoặc nguồn không hợp lệ trong bảng ảnh: {row['path']}")
        # Tên tương đối trong cây ảnh giữ nguyên khi chuyển dataset sang máy khác.
        source_path = root / label / PureWindowsPath(row["path"]).name
        if not source_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh trong bảng tra: {source_path}")
        row["path"] = source_path.as_posix()

    assigned = stratified_split(rows, cfg.data.split.to_dict(), cfg.project.seed)
    manifest = interim / "split_manifest.csv"
    interim.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=interim, suffix=".csv", delete=False, mode="w",
                                   encoding="utf-8", newline="")
    staging = Path(temporary.name)
    try:
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in assigned:
                source_path = Path(row["path"])
                target = processed / row["split"] / row["class"] / source_path.name
                writer.writerow({
                    **row,
                    "src_path": relative_manifest_path(manifest, source_path),
                    "path": relative_manifest_path(manifest, target),
                })
        staging.replace(manifest)
    finally:
        staging.unlink(missing_ok=True)
    return manifest


def manifest_sha256(manifest_path: Path) -> str:
    """Trả về SHA-256 để đối chiếu manifest giữa các lần train."""
    return sha256(manifest_path.read_bytes()).hexdigest()
