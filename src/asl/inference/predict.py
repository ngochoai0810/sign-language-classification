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

from pathlib import Path

from torch import nn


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
    raise NotImplementedError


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
    raise NotImplementedError


def predict_batch(model: nn.Module, image_paths: list[Path],
                  class_names: list[str], img_size: int,
                  device: str, topk: int = 3) -> list[dict]:
    """Predict nhiều ảnh một lượt, dùng cho notebook demo và cho --dir."""
    raise NotImplementedError
