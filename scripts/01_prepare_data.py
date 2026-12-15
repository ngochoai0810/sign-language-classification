"""Chuẩn bị dữ liệu và ghi split_manifest.csv.

Dùng --skip-ingest với cây merged đã có, hoặc --merged-dir để chỉ định cây ảnh
đã làm sạch. Dùng --resize-only để tạo ảnh từ manifest đã có hoặc --train-stats
để tính thống kê RGB trên ảnh train đã lưu.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from asl.config import load_config, setup_logging
from asl.data.split import SPLITS, resize_manifest, split


def main() -> None:
    parser = argparse.ArgumentParser(description="Chia tập, thu nhỏ ảnh hoặc tính thống kê train.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--skip-ingest", action="store_true", help="Dùng lại cây merged.")
    parser.add_argument("--merged-dir", type=Path, help="Cây ảnh đã làm sạch có _index.csv.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resize-only", action="store_true", help="Tạo ảnh từ manifest hiện có.")
    action.add_argument("--train-stats", action="store_true", help="Đếm lớp và tính mean/std RGB train.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if (args.resize_only or args.train_stats) and (args.skip_ingest or args.merged_dir is not None):
        parser.error("--resize-only và --train-stats dùng manifest đã có.")

    overrides = {}
    for option in args.set:
        key, separator, value = option.partition("=")
        if not separator or not key:
            parser.error("--set yêu cầu KEY=VALUE")
        overrides[key] = value
    cfg = load_config(args.config, overrides)
    setup_logging()

    if args.train_stats:
        from asl.data.transforms import compute_train_stats

        manifest = Path(cfg.paths.interim) / "split_manifest.csv"
        counts, mean, std = compute_train_stats(manifest)
        if counts.keys() != set(cfg.data.classes):
            raise ValueError("Các lớp trong tập train không khớp với cấu hình.")
        smallest = min(cfg.data.classes, key=counts.__getitem__)
        largest = max(cfg.data.classes, key=counts.__getitem__)
        print(f"Train: {counts.total():,d} ảnh, {len(counts)} lớp")
        print(f"Ít nhất: {smallest} ({counts[smallest]}) | Nhiều nhất: {largest} ({counts[largest]})")
        print("normalize:")
        for name, values in (("mean", mean), ("std", std)):
            print(f"  {name}: [" + ", ".join(f"{value:.6f}" for value in values) + "]")
        return

    if args.resize_only:
        manifest = Path(cfg.paths.interim) / "split_manifest.csv"
        size = cfg.data.get("pre_resize_size", 144)
        count = resize_manifest(manifest, Path(cfg.paths.processed), size)
        print(f"Đã lưu {count:,d} ảnh {size}×{size} trong {cfg.paths.processed}")
        return

    mode = cfg.data.get("preparation", {}).get("mode", "legacy")
    if mode == "curated" and not args.skip_ingest and args.merged_dir is None:
        from asl.data.prepare_curated import prepare_curated

        prepare_curated(cfg)
        return

    root = args.merged_dir
    if root is None and not args.skip_ingest:
        from asl.data.clean import clean
        from asl.data.merge import merge
        from asl.data.sources import ingest_all

        ingest_all(cfg)
        root = merge(cfg)
        clean(cfg, root)

    manifest = split(cfg, root)
    resize_manifest(manifest, Path(cfg.paths.processed), cfg.data.pre_resize_size)
    with manifest.open(encoding="utf-8", newline="") as handle:
        counts = Counter((row["class"], row["split"]) for row in csv.DictReader(handle))

    classes = cfg.data.classes
    print(f"{'class':<8}" + "".join(f"{name:>8}" for name in SPLITS))
    for label in classes:
        print(f"{label:<8}" + "".join(f"{counts[label, name]:>8,d}" for name in SPLITS))
    print(f"{'total':<8}" + "".join(
        f"{sum(counts[label, name] for label in classes):>8,d}" for name in SPLITS
    ))
    print(manifest)


if __name__ == "__main__":
    main()
