"""ASLDataset đọc từ split_manifest.csv, và builder cho 3 DataLoader.

Spec: docs/specs/01-data-pipeline.md mục 9
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from asl.config import Config


class ASLDataset(Dataset):
    """Một split của dữ liệu, đọc danh sách ảnh từ manifest.

    Ngoài nhãn, dataset lưu song song self.sources và self.members để bước
    đánh giá tính được accuracy tách theo nguồn (metrics_by_source.csv).
    """

    def __init__(self, manifest_path: Path, split: str,
                 classes: list[str], transform) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Đọc bằng cv2.imread rồi cvtColor(BGR2RGB).

        Albumentations nhận RGB. Quên bước chuyển này thì màu bị đảo và trọng
        số pretrain ImageNet mất tác dụng.
        """
        raise NotImplementedError


def seed_worker(worker_id: int) -> None:
    """Seed từng worker, nếu không mỗi worker augment theo chuỗi random khác."""
    raise NotImplementedError


def build_dataloaders(cfg: Config) -> dict[str, DataLoader]:
    """Trả về {"train": ..., "val": ..., "test": ...}.

    shuffle=True chỉ cho train. drop_last=False. pin_memory=True khi có CUDA.
    generator=torch.Generator().manual_seed(cfg.project.seed).
    """
    raise NotImplementedError
