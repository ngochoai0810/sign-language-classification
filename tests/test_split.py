"""Kiểm tỷ lệ chia, nhóm người/buổi quay và manifest."""

import csv
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copytree
from string import ascii_uppercase
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

from asl.data._common import write_index
from asl.data.split import (
    manifest_sha256, resize_manifest, resolve_manifest_path, split, stratified_split,
)

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


class SplitTest(unittest.TestCase):
    def test_split_is_stratified_and_keeps_groups_together(self):
        items = []
        for label in ascii_uppercase:
            for source in ("grassknoted", "asl_hg", "self_collected"):
                count = 30 if source == "grassknoted" else 6
                for i in range(count):
                    items.append({
                        "path": f"{source}/{label}/{i}.jpg",
                        "source": source, "class": label,
                        "member": f"P{i % 3}" if source == "asl_hg" else "",
                        "session": f"day{i % 3}" if source == "self_collected" else "",
                    })

        rows = stratified_split(items, RATIOS, seed=42)
        self.assertEqual(rows, stratified_split(items[::-1], RATIOS, seed=42))
        self.assertCountEqual([row["path"] for row in rows], [row["path"] for row in items])
        counts = Counter(row["split"] for row in rows)
        groups = defaultdict(set)
        for row in rows:
            group = row["member"] or row["session"]
            if group:
                groups[row["source"], group].add(row["split"])
        self.assertTrue(all(len(partitions) == 1 for partitions in groups.values()))

        for name, ratio in RATIOS.items():
            self.assertAlmostEqual(counts[name] / len(rows), ratio, delta=0.01)
            pairs = {(row["class"], row["source"]) for row in rows if row["split"] == name}
            self.assertEqual(pairs, {(row["class"], row["source"]) for row in items})

    def test_duplicate_image_is_rejected(self):
        row = {"path": "A/one.jpg", "class": "A", "source": "grassknoted"}
        with self.assertRaisesRegex(ValueError, "đường dẫn bị lặp"):
            stratified_split([row, row], RATIOS, seed=42)

    def test_manifest_rebases_paths_after_moving_the_dataset(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            merged = root / "moved" / "A"
            merged.mkdir(parents=True)
            rows = []
            for i in range(10):
                filename = f"{i}.jpg"
                (merged / filename).touch()
                rows.append({"path": f"D:/old/merged/A/{filename}", "class": "A",
                             "source": "grassknoted"})
            write_index(merged.parent / "_index.csv", rows)
            cfg = SimpleNamespace(
                paths=SimpleNamespace(interim=root / "interim", processed=root / "processed"),
                project=SimpleNamespace(seed=42),
                data=SimpleNamespace(classes=["A"], split=SimpleNamespace(to_dict=lambda: RATIOS)),
            )

            manifest = split(cfg, merged.parent)
            original_hash = manifest_sha256(manifest)
            self.assertEqual(original_hash, manifest_sha256(split(cfg, merged.parent)))
            with manifest.open(encoding="utf-8", newline="") as handle:
                assigned = list(csv.DictReader(handle))
            self.assertEqual(len(assigned), 10)
            new_root = root / "relocated"
            copytree(merged.parent, new_root / merged.parent.name)
            relocated_manifest = new_root / "interim" / manifest.name
            relocated_manifest.parent.mkdir()
            relocated_manifest.write_bytes(manifest.read_bytes())
            for row in assigned:
                self.assertFalse(Path(row["src_path"]).is_absolute())
                self.assertFalse(Path(row["path"]).is_absolute())
                source = resolve_manifest_path(manifest, row["src_path"])
                self.assertEqual(source.parent, merged.resolve())
                self.assertTrue(source.is_file())
                self.assertEqual(resolve_manifest_path(manifest, row["path"]),
                                 cfg.paths.processed / row["split"] / "A" / source.name)
                moved_source = resolve_manifest_path(relocated_manifest, row["src_path"])
                self.assertEqual(moved_source, new_root / "moved" / "A" / source.name)
                self.assertTrue(moved_source.is_file())
                self.assertEqual(resolve_manifest_path(relocated_manifest, row["path"]),
                                 new_root / "processed" / row["split"] / "A" / source.name)

    def test_resize_manifest_preserves_aspect_ratio_and_assignments(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            processed = root / "processed"
            manifest = root / "split_manifest.csv"
            rows = []
            color = (240, 100, 40)
            cases = [("train", (200, 100), (0, 36, 144, 108)),
                     ("val", (100, 200), (36, 0, 108, 144)),
                     ("test", (100, 100), (0, 0, 144, 144))]
            for name, dimensions, _ in cases:
                source = root / f"{name}.png"
                Image.new("RGB", dimensions, color).save(source)
                destination = processed / name / "A" / source.name
                if name != "train":
                    source = source.relative_to(root)
                    destination = destination.relative_to(root)
                rows.append({"src_path": source, "path": destination, "split": name, "class": "A"})
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            original = manifest.read_bytes()

            self.assertEqual(resize_manifest(manifest, processed, 144), len(cases))
            self.assertEqual(manifest.read_bytes(), original)
            for (_, dimensions, bounds), row in zip(cases, rows):
                with Image.open(resolve_manifest_path(manifest, row["path"])) as output:
                    self.assertEqual(output.size, (144, 144))
                    self.assertEqual(output.mode, "RGB")
                    self.assertEqual(output.getbbox(), bounds)
                    self.assertEqual(output.getpixel((72, 72)), color)
                with Image.open(resolve_manifest_path(manifest, row["src_path"])) as source:
                    self.assertEqual(source.size, dimensions)

            with self.assertRaisesRegex(ValueError, "Đường dẫn ảnh đầu ra"):
                resize_manifest(manifest, root / "other", 144)
            self.assertFalse((root / "other").exists())
