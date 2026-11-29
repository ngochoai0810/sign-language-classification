"""Training loop và validation loop, VIẾT TAY.

Không dùng PyTorch Lightning hay trainer có sẵn: training loop, optimizer step
và checkpoint logic đúng là những thứ thầy sẽ hỏi.

Spec: docs/specs/03-training.md mục 2 và 3
"""

from __future__ import annotations

from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from asl.config import Config


def build_optimizer(model: nn.Module, cfg: Config):
    """Adam hoặc SGD theo cfg.training.optimizer."""
    raise NotImplementedError


def build_scheduler(optimizer, cfg: Config):
    """ReduceLROnPlateau trên val_loss, hoặc None nếu scheduler.name là none."""
    raise NotImplementedError


def make_run_id(cfg: Config) -> str:
    """run_id = <model>_<init>_<YYYYMMDD-HHMM>.

    Ví dụ: resnet18_scratch_20261129-1430
    """
    raise NotImplementedError


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion,
                    optimizer, device: str,
                    scaler=None) -> dict[str, float]:
    """Một epoch train. Trả về {"loss": ..., "acc": ...}.

    model.train() ở đầu - ảnh hưởng BatchNorm (dùng thống kê batch hay thống kê
    chạy) và Dropout.

    Với mỗi batch:
        optimizer.zero_grad(set_to_none=True)
        với autocast (nếu có CUDA): logits = model(x); loss = criterion(...)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    """
    raise NotImplementedError


def validate(model: nn.Module, loader: DataLoader, criterion,
             device: str) -> dict[str, float]:
    """Một lượt validate. Trả về {"loss": ..., "acc": ...}.

    model.eval() và torch.no_grad() đều BẮT BUỘC. Quên eval() thì val accuracy
    sai lệch và dao động vô cớ. Bỏ no_grad() thì tốn gấp đôi bộ nhớ.
    """
    raise NotImplementedError


def fit(cfg: Config, resume: Path | None = None) -> Path:
    """Train trọn vẹn một run.

    Sinh ra trong outputs/runs/<run_id>/:
        config.yaml, best.pth, last.pth, history.csv,
        model_summary.txt, class_names.json, train.log

    history.csv một hàng mỗi epoch:
        epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s

    resume: đường dẫn last.pth. Nạp state_dict, optimizer_state, epoch và
    best_val_acc rồi train tiếp từ epoch + 1, ghi tiếp vào history.csv cũ thay
    vì tạo run mới. Cần vì Colab hay ngắt giữa run.

    Returns:
        Đường dẫn outputs/runs/<run_id>.
    """
    raise NotImplementedError
