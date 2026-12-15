"""Cắt vùng tay với chính sách cố định của thử nghiệm test sau crop."""
from math import ceil, floor
from pathlib import Path
import weakref

import numpy as np
from PIL import Image


class HandCropper:
    """MediaPipe chỉ tìm vùng tay; giữ hướng ảnh và lề 20% mỗi phía."""

    def __init__(self, model_path: Path):
        import mediapipe as mp
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes(),
                                             delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._cleanup = weakref.finalize(self, self.detector.close)

    def crop(self, image: Image.Image) -> tuple[Image.Image, dict]:
        """Trả về ảnh crop gốc, chưa resize/JPEG; fallback giữ toàn khung."""
        image = image.convert("RGB")
        width, height = image.size
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                    data=np.asarray(image)))
        if not result.hand_landmarks:
            return image, dict(status="not_detected", box=[0, 0, width, height])
        xs = [point.x * width for point in result.hand_landmarks[0]]
        ys = [point.y * height for point in result.hand_landmarks[0]]
        side = max(max(xs)-min(xs), max(ys)-min(ys)) * 1.4
        center_x, center_y = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        box = [max(0, floor(center_x-side/2)), max(0, floor(center_y-side/2)),
               min(width, ceil(center_x+side/2)), min(height, ceil(center_y+side/2))]
        if box[2]-box[0] < 10 or box[3]-box[1] < 10:
            return image, dict(status="invalid_box", box=[0, 0, width, height])
        return image.crop(tuple(box)), dict(status="cropped", box=box)

    def close(self):
        self._cleanup()
