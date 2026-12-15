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

from asl.models import registry
from asl.data.transforms import build_eval_tf
from asl.data._common import IMAGE_EXTS, iter_images
from asl.data.split import resize_and_write
from asl.config import Config
import numpy as np
import cv2
import tempfile
import logging
import torch
from pathlib import Path

from torch import nn


LOG = logging.getLogger(__name__)


def _read_rgb(path: Path, pre_resize_size: int, curated: bool = False) -> np.ndarray:
    """Pre-resize bằng đúng hàm đã tạo ảnh train/val/test rồi mới đọc."""
    if not path.is_file():
        raise FileNotFoundError(f"không tìm thấy ảnh: {path}")
    with tempfile.TemporaryDirectory() as tmp:
        suffix = path.suffix.lower()
        out = Path(tmp) / ("x.jpg" if curated else "x" + (suffix if suffix in IMAGE_EXTS else ".png"))
        if curated:
            from PIL import Image, ImageOps
            from asl.data.prepare_curated import letterbox
            with Image.open(path) as opened:
                prepared = letterbox(ImageOps.exif_transpose(opened).convert("RGB"), pre_resize_size)
            prepared.save(out, quality=95)
        else:
            resize_and_write(path, out, pre_resize_size)
        image = cv2.imdecode(np.fromfile(out, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def list_images(folder: Path) -> list[Path]:
    """Các file ảnh trong folder, theo thứ tự tên."""
    return list(iter_images(Path(folder)))


def label_from_filename(path: Path, class_names: list[str]) -> str | None:
    """Nhãn thật suy từ tên file: K.jpg hoặc K_an.jpg -> K, khác thì None."""
    head = Path(path).stem.split("_")[0].upper()
    return head if head in class_names else None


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

    Returns:
        (model ở chế độ eval, class_names, img_size)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"không tìm thấy checkpoint: {ckpt_path}")
    # weights_only=False vì checkpoint chứa cfg. Chỉ nạp file do nhóm tự train.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"] if isinstance(ckpt["cfg"], Config) else Config(ckpt["cfg"])
    model = registry.build_model(cfg, load_weights=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    # Gắn kèm để predict_image gọi được build_eval_tf(cfg).
    model.cfg = cfg
    model.info = {"run_id": ckpt_path.resolve().parent.name,
                  "epoch": ckpt["epoch"], "val_acc": ckpt["val_acc"],
                  "device": device}
    LOG.info("Đã nạp %s (epoch %s, val_acc %.4f, %s)", model.info["run_id"],
             ckpt["epoch"], ckpt["val_acc"], device)
    return model, list(ckpt["class_names"]), int(ckpt["img_size"])


def predict_image(model: nn.Module, image_path: Path,
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3) -> dict:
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
        {"class": str, "confidence": float, "topk": [(str, float), ...]}
    """
    return predict_batch(model, [image_path], class_names, img_size, device, topk)[0]


def predict_batch(model: nn.Module, image_paths: list[Path],
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3) -> list[dict]:
    """Predict nhiều ảnh một lượt, dùng cho notebook demo và cho --dir."""
    if model.cfg.data.img_size != img_size:
        raise ValueError("img_size không khớp cfg trong checkpoint")
    transform = build_eval_tf(model.cfg)
    size = model.cfg.data.get("pre_resize_size", img_size)
    curated = model.cfg.data.get("preparation", {}).get("mode") == "curated"
    results = []
    for start in range(0, len(image_paths), 32):
        paths = image_paths[start:start + 32]
        batch = torch.stack([transform(image=_read_rgb(Path(p), size, curated))["image"]
                             for p in paths]).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1)
        values, indices = probs.topk(min(topk, len(class_names)), dim=1)
        for p, vs, ids in zip(paths, values.tolist(), indices.tolist()):
            top = [(class_names[i], v) for i, v in zip(ids, vs)]
            results.append({"path": Path(p), "class": top[0][0],
                            "confidence": top[0][1], "topk": top})
    return results
