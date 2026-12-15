"""ASLDataset đọc từ split_manifest.csv, và builder cho 3 DataLoader.

Spec: docs/specs/01-data-pipeline.md mục 9
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from asl.config import Config
from asl.data.split import SPLITS, resolve_manifest_path
from asl.data.transforms import build_eval_tf, build_train_tf


class ASLDataset(Dataset):
    """Một split của dữ liệu, đọc danh sách ảnh từ manifest.

    Ngoài nhãn, dataset lưu song song self.sources và self.members để bước
    đánh giá tính được accuracy tách theo nguồn (metrics_by_source.csv).
    """

    def __init__(self, manifest_path: Path, split: str,
                 classes: list[str], transform) -> None:
        if split not in SPLITS:
            raise ValueError(f"Tập dữ liệu không hợp lệ: {split}")
        manifest_path = Path(manifest_path)
        self.classes = sorted(classes)
        self.class_to_idx = {label: index for index, label in enumerate(self.classes)}
        self.transform = transform
        self.paths: list[Path] = []
        self.labels: list[int] = []
        self.sources: list[str] = []
        self.members: list[str] = []

        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"path", "class", "split"} <= set(reader.fieldnames or ()):
                raise ValueError(f"Manifest thiếu cột bắt buộc: {manifest_path}")
            for row in reader:
                if row["split"] != split:
                    continue
                label = row["class"]
                if label not in self.class_to_idx or not row["path"]:
                    raise ValueError(f"Nhãn hoặc đường dẫn không hợp lệ tại dòng {reader.line_num}.")
                self.paths.append(resolve_manifest_path(manifest_path, row["path"]))
                self.labels.append(self.class_to_idx[label])
                self.sources.append(row.get("source") or "")
                self.members.append(row.get("member") or "")
        if not self.paths:
            raise ValueError(f"Manifest không có ảnh cho tập {split}: {manifest_path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Đọc ảnh ở đường dẫn Unicode và chuyển BGR sang RGB cho transform."""
        path = self.paths[idx]
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if image is None:
            raise ValueError(f"Không giải mã được ảnh: {path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image=rgb)["image"], self.labels[idx]


def seed_worker(worker_id: int) -> None:
    """Đồng bộ seed Python, NumPy và Albumentations với seed của worker."""
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)
    worker = get_worker_info()
    if worker is not None:
        reseed = getattr(worker.dataset.transform, "set_random_seed", None)
        if reseed is not None:
            reseed(seed)


def build_dataloaders(cfg: Config) -> dict[str, DataLoader]:
    """Tạo ba DataLoader, chỉ dùng augmentation và shuffle cho train."""
    manifest = Path(cfg.paths.interim) / "split_manifest.csv"
    metadata = manifest.parent / "preparation.json"
    if metadata.is_file():
        import hashlib
        import json
        prepared = json.loads(metadata.read_text(encoding="utf-8"))
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != prepared["manifest_sha256"]:
            raise ValueError("Manifest đã đổi sau tiền xử lý. Hãy chuẩn bị lại dữ liệu.")
        settings = prepared["data"]
        if cfg.data.img_size != settings["img_size"]:
            raise ValueError("Kích thước đầu vào không khớp metadata của processed.")
        if cfg.data.augment.get("online_enabled", True):
            raise ValueError("Processed đã có augmentation offline. Tắt online_enabled khi train.")
        for key in ("mean", "std"):
            if not np.allclose(cfg.data.normalize.get(key), settings["normalize"][key], atol=1e-7):
                raise ValueError("Normalization không khớp thống kê train của processed.")
    loaders = {}
    for name in SPLITS:
        training = name == "train"
        transform = build_train_tf(cfg) if training else build_eval_tf(cfg)
        dataset = ASLDataset(manifest, name, cfg.data.classes, transform)
        loaders[name] = DataLoader(
            dataset,
            batch_size=cfg.training.batch_size,
            shuffle=training,
            num_workers=cfg.training.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(cfg.project.seed),
        )
    return loaders
