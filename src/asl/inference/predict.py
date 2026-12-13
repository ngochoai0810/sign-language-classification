"""Nạp best.pth và predict một hoặc nhiều ảnh.

CÁI BẪY LỚN NHẤT của phần này không phải model sai, mà là TIỀN XỬ LÝ LỆCH. Nếu
lúc train ảnh được resize 224 và normalize ImageNet, mà lúc predict chỉ
resize + /255.0, thì model vẫn chạy, vẫn trả về một chữ cái, và chữ đó SAI -
không có thông báo lỗi nào.

Hai quy tắc chống lại nó:
  1. KHÔNG viết lại transform ở đây. Gọi build_eval_tf() từ asl.data.transforms,
     cùng một hàm mà val và test đã dùng.
  2. Đọc class_names và img_size TỪ CHECKPOINT, không hardcode, không
     os.listdir().

Spec: docs/specs/05-deployment.md mục 1 và 2
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from asl.config import Config
from asl.data.transforms import build_eval_tf
from asl.models import registry

logger = logging.getLogger(__name__)


def pick_device(device: str | None = None) -> str:
    """cuda nếu có, ngược lại cpu; hoặc đúng giá trị người dùng chỉ định."""
    if device:
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("yêu cầu %s nhưng máy không có CUDA, dùng cpu", device)
            return "cpu"
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _as_config(obj: Any) -> Config:
    """Checkpoint có thể lưu cfg dạng Config hoặc dict thô; trả về Config."""
    if isinstance(obj, Config):
        return obj
    if isinstance(obj, dict):
        return Config(raw=obj)
    raise TypeError(f"không hiểu kiểu cfg trong checkpoint: {type(obj).__name__}")


def _build_architecture(cfg: Config, n_classes: int) -> nn.Module:
    """Dựng đúng kiến trúc như lúc train.

    Nhánh pretrain của registry sẽ tải trọng số ImageNet từ mạng rồi bị
    load_state_dict ghi đè ngay. Trên máy phòng thi không có mạng thì bước tải
    làm sập demo, nên nếu tải lỗi ta dựng cùng kiến trúc torchvision với
    weights=None (cùng tên key, cùng shape), vì trọng số thật nằm trong
    checkpoint.
    """
    try:
        return registry.build_model(cfg)
    except (OSError, RuntimeError) as exc:
        if not (cfg.model.name == "resnet18" and cfg.model.pretrained):
            raise
        logger.warning("không tải được trọng số ImageNet (%s); dựng ResNet-18 "
                       "torchvision rỗng, trọng số lấy từ checkpoint", exc)
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model


def load_model_for_inference(ckpt_path: Path,
                             device: str | None = None
                             ) -> tuple[nn.Module, list[str], int]:
    """Nạp checkpoint và dựng lại mô hình ở chế độ eval.

    Thứ tự:
        1. ckpt = torch.load(ckpt_path, map_location=device)
        2. lấy cfg, class_names, img_size, model_name, pretrained từ ckpt
        3. model = registry.build_model(cfg) - dựng lại ĐÚNG kiến trúc.
           Nếu lúc train là nhánh scratch mà lúc load lại dựng nhánh pretrain,
           load_state_dict sẽ báo lỗi key không khớp, nên bước này tự bảo vệ.
        4. model.load_state_dict(ckpt["state_dict"])
        5. model.eval() và model.to(device)
        6. log run_id, epoch, val_acc của checkpoint - để lúc demo biết chắc
           mình đang chạy đúng mô hình nào

    Ngoài giá trị trả về, hàm gắn hai thuộc tính lên model để predict_image
    dùng lại ĐÚNG transform lúc train:
        model.asl_eval_tf   transform từ build_eval_tf(cfg)
        model.asl_cfg       cfg đã lưu trong checkpoint
        model.asl_info      {"run_id", "epoch", "val_acc", "img_size", "device"}

    Returns:
        (model ở chế độ eval, class_names, img_size)
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"không tìm thấy checkpoint {ckpt_path}\n"
            f"  train trước (python scripts/02_train.py --config <cfg>) hoặc "
            f"chép best.pth từ Drive về")
    device = pick_device(device)

    # weights_only=False: checkpoint là file do chính nhóm tạo ra và chứa cfg,
    # không chỉ tensor. Không nạp file lạ bằng cách này.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    required = ("state_dict", "class_names", "img_size", "cfg")
    missing = [k for k in required if k not in ckpt]
    if missing:
        raise KeyError(f"checkpoint {ckpt_path} thiếu khoá {missing}; "
                       f"có: {sorted(ckpt)}")

    cfg = _as_config(ckpt["cfg"])
    class_names: list[str] = list(ckpt["class_names"])
    img_size = int(ckpt["img_size"])
    if int(cfg.data.img_size) != img_size:
        raise ValueError(f"checkpoint tự mâu thuẫn: img_size={img_size} nhưng "
                         f"cfg.data.img_size={cfg.data.img_size}")

    model = _build_architecture(cfg, len(class_names))
    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError as exc:
        raise RuntimeError(
            f"trọng số không khớp kiến trúc dựng từ cfg "
            f"(model_name={ckpt.get('model_name')}, "
            f"pretrained={ckpt.get('pretrained')}): {exc}") from exc
    model.to(device).eval()

    model.asl_eval_tf = build_eval_tf(cfg)
    model.asl_cfg = cfg
    model.asl_info = {
        "run_id": ckpt_path.parent.name,
        "epoch": ckpt.get("epoch"),
        "val_acc": ckpt.get("val_acc"),
        "img_size": img_size,
        "device": device,
    }
    val_acc = ckpt.get("val_acc")
    logger.info("đã nạp %s | run_id=%s | epoch=%s | val_acc=%s | img_size=%d | "
                "%d class | device=%s",
                ckpt_path.name, ckpt_path.parent.name, ckpt.get("epoch"),
                f"{val_acc:.4f}" if isinstance(val_acc, float) else val_acc,
                img_size, len(class_names), device)
    return model, class_names, img_size


def read_image_rgb(image_path: Path) -> np.ndarray:
    """Đọc ảnh thành mảng RGB uint8.

    Dùng np.fromfile + imdecode thay cv2.imread, vì cv2.imread trên Windows
    không đọc được đường dẫn có dấu tiếng Việt.

    Raises:
        FileNotFoundError: Không có file.
        ValueError: File không phải ảnh đọc được.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"không tìm thấy ảnh {image_path}")
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"không đọc được {image_path} như một ảnh")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _get_tf(model: nn.Module, transform):
    tf = transform if transform is not None else getattr(model, "asl_eval_tf", None)
    if tf is None:
        raise ValueError(
            "không có eval transform: nạp model bằng load_model_for_inference "
            "(nó gắn model.asl_eval_tf), hoặc truyền transform=build_eval_tf(cfg)")
    return tf


def _to_results(probs: torch.Tensor, paths: list[Path],
                class_names: list[str], topk: int) -> list[dict]:
    k = max(1, min(topk, len(class_names)))
    top_p, top_i = probs.topk(k, dim=1)
    out = []
    for path, ps, idx in zip(paths, top_p.tolist(), top_i.tolist()):
        tops = [(class_names[i], float(p)) for i, p in zip(idx, ps)]
        out.append({"path": Path(path), "class": tops[0][0],
                    "confidence": tops[0][1], "topk": tops})
    return out


@torch.no_grad()
def predict_batch(model: nn.Module, image_paths: list[Path],
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3,
                  batch_size: int = 32, transform=None) -> list[dict]:
    """Predict nhiều ảnh một lượt, dùng cho notebook demo và cho --dir.

    Ảnh không đọc được không làm sập cả lượt: kết quả của ảnh đó là
    {"path", "error"} và các ảnh còn lại vẫn được dự đoán. Kết quả giữ đúng
    thứ tự image_paths.
    """
    tf = _get_tf(model, transform)
    model.eval()
    results: list[dict | None] = [None] * len(image_paths)

    ok_idx: list[int] = []
    tensors: list[torch.Tensor] = []
    for i, p in enumerate(image_paths):
        try:
            x = tf(image=read_image_rgb(p))["image"]
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("bỏ qua %s: %s", p, exc)
            results[i] = {"path": Path(p), "error": str(exc)}
            continue
        if tuple(x.shape[-2:]) != (img_size, img_size):
            raise ValueError(f"transform ra ảnh {tuple(x.shape)} nhưng "
                             f"checkpoint cần img_size={img_size}")
        ok_idx.append(i)
        tensors.append(x)

    for start in range(0, len(tensors), batch_size):
        chunk = torch.stack(tensors[start:start + batch_size]).to(device)
        # Model trả LOGIT; softmax ở đây mới ra xác suất đọc được.
        probs = torch.softmax(model(chunk), dim=1).cpu()
        idxs = ok_idx[start:start + batch_size]
        for i, r in zip(idxs, _to_results(
                probs, [image_paths[j] for j in idxs], class_names, topk)):
            results[i] = r
    return results  # type: ignore[return-value]


def predict_image(model: nn.Module, image_path: Path,
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3, transform=None) -> dict:
    """Predict một ảnh.

    Thứ tự:
        1. cv2.imread -> cvtColor(BGR2RGB)
        2. build_eval_tf(cfg) áp lên ảnh
        3. unsqueeze(0) thành batch 1
        4. with torch.no_grad(): logits = model(x)
        5. probs = torch.softmax(logits, dim=1)
           Model trả LOGIT, phải softmax ở đây mới có xác suất đọc được.
        6. topk và map index về class_names[i]

    Returns:
        {"path": Path, "class": str, "confidence": float,
         "topk": [(str, float), ...]}

    Raises:
        FileNotFoundError, ValueError: ảnh không có hoặc không đọc được.
    """
    # Đi cùng một đường với predict_batch để hai chỗ không bao giờ lệch nhau.
    res = predict_batch(model, [Path(image_path)], class_names, img_size,
                        device, topk=topk, transform=transform)[0]
    if "error" in res:
        raise ValueError(res["error"])
    return res
