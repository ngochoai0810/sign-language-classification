"""Băm ảnh, chọn ảnh đa dạng, và loại ảnh lỗi / quá nhỏ / trùng.

Chạy SAU bước gộp, trên data/interim/merged/ — xem đầu merge.py về thứ tự.

Hai bộ công khai đều là khung hình liên tiếp của một lần quay, không phải ảnh
rời. Đo thực tế trên dữ liệu đã tải: trong 100 ảnh chữ U của một người trong
ASL-HG, khoảng cách Hamming LỚN NHẤT giữa hai ảnh bất kỳ chỉ là 4. Vì vậy
sources.py chọn ảnh đa dạng ngay lúc lấy mẫu (select_diverse) thay vì bốc
ngẫu nhiên rồi để bước này vứt đi một nửa.

Spec: docs/specs/01-data-pipeline.md mục 5
"""

from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from asl.config import Config
from asl.data._common import INDEX_NAME, read_index, write_index

LOG = logging.getLogger(__name__)

#: Cạnh của ảnh thu nhỏ dùng để băm. dHash so sánh cột liền kề nên cần 9 cột.
_HASH_W, _HASH_H = 9, 8

#: Bảng tra số bit 1 của một byte, để đếm Hamming distance bằng numpy.
_POPCOUNT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(1).astype(np.uint8)


def phash(image_path: Path) -> int:
    """Perceptual hash 64-bit của một ảnh (dHash: so sánh cột liền kề).

    Tự viết thay vì dùng thư viện ImageHash để bớt một phụ thuộc — spec 01
    mục 5 cho phép cả hai. Dùng chế độ draft của PIL để JPEG được giải mã
    thẳng ở kích thước nhỏ, nhanh hơn nhiều lần so với giải mã đủ rồi resize.
    """
    with Image.open(image_path) as im:
        im.draft("L", (_HASH_W * 4, _HASH_H * 4))
        im = im.convert("L").resize((_HASH_W, _HASH_H), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hash_many(paths: list[Path], workers: int = 8) -> list[int | None]:
    """Băm nhiều ảnh song song. None nghĩa là không đọc được."""
    def one(p: Path) -> int | None:
        try:
            return phash(p)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, paths))


class HashCache:
    """Nhớ hash đã tính, khoá theo (đường dẫn, kích thước, mtime).

    Băm 104.000 ảnh mất hơn 4 phút. Lần chạy đầu phải trả giá đó, nhưng mọi
    lần sau — đổi n_per_class, chạy smoke rồi chạy thật, thêm ảnh nhóm tự
    chụp — đều đọc lại từ cache trong vài giây. Ảnh bị sửa hay thay thì mtime
    đổi nên cache tự hụt và tính lại.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self._data: dict[str, int] = {}
        self._dirty = False
        self._hits = 0
        self._misses = 0
        self._load()

    @staticmethod
    def _key(p: Path) -> str:
        try:
            st = p.stat()
            return f"{p}|{st.st_size}|{st.st_mtime_ns}"
        except OSError:
            return str(p)

    def _load(self) -> None:
        if not self.path or not self.path.is_file():
            return
        with self.path.open(encoding="utf-8", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) == 2:
                    self._data[row[0]] = int(row[1])
        LOG.info("cache hash: nạp %d mục từ %s", len(self._data), self.path)

    def save(self) -> None:
        if not self.path or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerows(self._data.items())
        LOG.info("cache hash: ghi %d mục (%d trúng, %d phải tính)",
                 len(self._data), self._hits, self._misses)
        self._dirty = False

    def hashes(self, paths: list[Path]) -> list[int | None]:
        keys = [self._key(p) for p in paths]
        todo = [(i, p) for i, (p, k) in enumerate(zip(paths, keys))
                if k not in self._data]
        self._hits += len(paths) - len(todo)
        self._misses += len(todo)
        if todo:
            computed = hash_many([p for _, p in todo])
            for (i, _), h in zip(todo, computed):
                if h is not None:
                    self._data[keys[i]] = h
            self._dirty = True
        return [self._data.get(k) for k in keys]


def hamming(a: int, b: int) -> int:
    """Hamming distance giữa hai hash."""
    return bin(a ^ b).count("1")


def hamming_matrix(hashes: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách Hamming từng cặp, tính bằng numpy.

    Vòng lặp Python trên 1500x1500 cặp mất hàng chục giây mỗi class; numpy
    làm trong vài chục mili giây.
    """
    x = np.asarray(hashes, dtype=">u8").view(np.uint8).reshape(len(hashes), 8)
    xor = x[:, None, :] ^ x[None, :, :]
    return _POPCOUNT[xor].sum(axis=2)


def _greedy_distinct(hashes: list[int], threshold: int,
                     limit: int | None = None) -> list[int]:
    """Chỉ số của các ảnh đôi một cách nhau hơn `threshold`, giữ ảnh đầu.

    Dừng sớm khi đã đủ `limit` ảnh.
    """
    if not hashes:
        return []
    dist = hamming_matrix(np.array(hashes, dtype=np.uint64))
    chosen: list[int] = []
    taken = np.zeros(len(hashes), dtype=bool)
    for i in range(len(hashes)):
        if taken[i]:
            continue
        chosen.append(i)
        taken |= dist[i] <= threshold
        if limit is not None and len(chosen) >= limit:
            break
    return chosen


def select_diverse(paths: list[Path], k: int | None, threshold: int,
                   hashes: list[int] | None = None,
                   cache: "HashCache | None" = None) -> list[Path]:
    """Chọn tối đa `k` ảnh đôi một KHÁC nhau quá `threshold` bit.

    Dùng lúc lấy mẫu trong sources.py. Nếu cả kho chỉ cho ra ít hơn `k` ảnh
    thật sự khác nhau thì trả về từng ấy — đó là trần thật của nguồn, và
    ingest_report sẽ ghi lại con số đó thay vì âm thầm nhận thiếu.
    """
    if not paths:
        return []
    if hashes is None:
        hashes = cache.hashes(paths) if cache else hash_many(paths)
    ok = [(p, h) for p, h in zip(paths, hashes) if h is not None]
    if not ok:
        return []
    idx = _greedy_distinct([h for _, h in ok], threshold, k)
    return [ok[i][0] for i in idx]


def find_duplicates(paths: list[Path], threshold: int,
                    hashes: list[int] | None = None) -> list[Path]:
    """Trả về danh sách ảnh TRÙNG cần bỏ, giữ lại ảnh đầu của mỗi nhóm.

    Chỉ dedup TRONG CÙNG MỘT CLASS. Hai ký hiệu khác nhau có thể có phash gần
    nhau nếu nền giống nhau, và bỏ oan sẽ làm lệch dữ liệu.
    """
    if len(paths) < 2:
        return []
    if hashes is None:
        hashes = hash_many(paths)
    keep = set(_greedy_distinct(hashes, threshold))
    return [p for i, p in enumerate(paths) if i not in keep]


def _probe(path: Path, min_side: int) -> tuple[Path, str, int | None]:
    """Đọc thử một ảnh. Trả về (đường dẫn, lý do loại hoặc "ok", hash)."""
    try:
        with Image.open(path) as im:
            w, h = im.size
        if min(w, h) < min_side:
            return path, "too_small", None
        return path, "ok", phash(path)
    except Exception:
        return path, "unreadable", None


def clean(cfg: Config, root: Path | None = None) -> Path:
    """Làm sạch toàn bộ root, ghi data/interim/clean_report.csv.

    Bỏ: ảnh không decode được, ảnh có min(h, w) < cfg.data.clean.min_side,
    ảnh trùng. Cảnh báo (không bỏ) nếu class lệch hơn imbalance_warn_factor
    lần median.

    Vì sources.py đã chọn ảnh đa dạng lúc lấy mẫu, bước này thường chỉ còn
    bắt được ảnh trùng CHÉO NGUỒN và ảnh hỏng. Nó vẫn cần thiết: đó là lưới
    an toàn cuối cùng, và ảnh nhóm tự chụp đi thẳng vào đây không qua lấy mẫu.

    Returns:
        Đường dẫn clean_report.csv.
    """
    interim = Path(cfg.paths.interim)
    root = Path(root) if root is not None else interim / "merged"
    opts = cfg.data.clean
    min_side, threshold = opts.min_side, opts.phash_threshold

    rows = read_index(root)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)

    LOG.info("làm sạch %d ảnh qua %d class (min_side=%d, phash<=%d)",
             len(rows), len(by_class), min_side, threshold)

    stats: dict[str, Counter] = {}
    kept_rows: list[dict] = []
    removed: list[str] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        for cls in sorted(by_class):
            entries = by_class[cls]
            paths = [Path(r["path"]) for r in entries]
            results = list(pool.map(lambda p: _probe(p, min_side), paths))

            counter = Counter(n_before=len(entries))
            good: list[Path] = []
            hashes: list[int] = []
            bad: set[Path] = set()
            for p, why, h in results:
                if why == "ok":
                    good.append(p)
                    hashes.append(h)
                else:
                    counter[why] += 1
                    bad.add(p)

            dupes = set(find_duplicates(good, threshold, hashes))
            counter["duplicate"] = len(dupes)

            drop = bad | dupes
            removed.extend(str(p) for p in drop)
            kept_rows.extend(r for r in entries if Path(r["path"]) not in drop)
            counter["n_after"] = len(entries) - len(drop)
            stats[cls] = counter

    for path in removed:
        Path(path).unlink(missing_ok=True)
    LOG.info("đã xoá %d ảnh, còn %d", len(removed), len(kept_rows))

    write_index(root / INDEX_NAME, kept_rows)
    report = _write_report(interim / "clean_report.csv", stats, rows, kept_rows)
    _warn_imbalance(stats, opts.imbalance_warn_factor)
    return report


def _write_report(path: Path, stats: dict[str, Counter],
                  before: list[dict], after: list[dict]) -> Path:
    """clean_report.csv: mỗi class một hàng tổng, cộng một hàng mỗi nguồn."""
    pre: dict[tuple[str, str], int] = defaultdict(int)
    post: dict[tuple[str, str], int] = defaultdict(int)
    for r in before:
        pre[(r["class"], r["source"])] += 1
    for r in after:
        post[(r["class"], r["source"])] += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "source", "n_before", "n_unreadable",
                    "n_too_small", "n_duplicate", "n_after"])
        for cls in sorted(stats):
            c = stats[cls]
            for src in sorted(s for k, s in pre if k == cls):
                w.writerow([cls, src, pre[(cls, src)], "", "", "",
                            post[(cls, src)]])
            w.writerow([cls, "ALL", c["n_before"], c["unreadable"],
                        c["too_small"], c["duplicate"], c["n_after"]])
    LOG.info("đã ghi %s", path)
    return path


def _warn_imbalance(stats: dict[str, Counter], factor: float) -> None:
    """Cảnh báo (không bỏ) nếu một class lệch quá nhiều so với median."""
    after = {c: s["n_after"] for c, s in stats.items()}
    if not after:
        return
    med = median(after.values())
    if med == 0:
        return
    off = {c: n for c, n in after.items() if n > med * factor or n * factor < med}
    if off:
        LOG.warning("class lệch hơn %.1f lần so với median (%d): %s",
                    factor, med,
                    ", ".join(f"{c}={n}" for c, n in sorted(off.items())))
    else:
        LOG.info("các class cân bằng quanh median %d ảnh", med)
