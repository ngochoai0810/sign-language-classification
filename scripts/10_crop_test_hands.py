"""Tìm khung tay cho toàn bộ test; chạy bằng môi trường MediaPipe riêng."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/interim/split_manifest.csv"))
    parser.add_argument("--model", type=Path, default=Path("outputs/scratch_comparison_retrain/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=Path("outputs/hand_crop_test"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)
    model_bytes = args.model.read_bytes()
    manifest_bytes = args.manifest.read_bytes()
    # Chính sách này cố định trước khi đo accuracy: IMAGE, một tay, ngưỡng 0.5.
    policy = dict(started_at=datetime.now().isoformat(timespec="seconds"),
                  mediapipe_version=mp.__version__, detector_pretrained=True,
                  detector_use="Experimental crop only, explicitly authorized by user",
                  model_url="https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task",
                  detector_sha256=hashlib.sha256(model_bytes).hexdigest(),
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  running_mode="IMAGE", num_hands=1,
                  min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                  padding_each_side=0.2, square_box=True,
                  missing_hand="keep original processed image; do not discard",
                  rotation=False, label_used_for_detection=False)
    policy_file = args.output / "crop_policy.json"
    policy_file.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes,
                                         delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
    output_rows = []
    started = perf_counter()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for index, row in enumerate(rows):
            original = (args.manifest.parent / row["src_path"]).resolve()
            original_bytes = original.read_bytes()
            if row.get("src_sha256") and hashlib.sha256(original_bytes).hexdigest() != row["src_sha256"]:
                raise ValueError(f"Ảnh gốc đã thay đổi từ lúc train: {original}")
            with Image.open(BytesIO(original_bytes)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = image.size
            detection_started = perf_counter()
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                              data=np.asarray(image)))
            detection_ms = (perf_counter() - detection_started) * 1000
            status = "not_detected"
            bounds = (0, 0, width, height)
            # Tất cả 21 điểm, gồm đầu ngón và cổ tay; không suy nhãn chữ từ detector.
            if result.hand_landmarks:
                points = result.hand_landmarks[0]
                xs = [point.x * width for point in points]
                ys = [point.y * height for point in points]
                side = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.4
                center_x = (min(xs) + max(xs)) / 2
                center_y = (min(ys) + max(ys)) / 2
                bounds = (max(0, math.floor(center_x - side/2)),
                          max(0, math.floor(center_y - side/2)),
                          min(width, math.ceil(center_x + side/2)),
                          min(height, math.ceil(center_y + side/2)))
                if bounds[2] - bounds[0] >= 10 and bounds[3] - bounds[1] >= 10:
                    status = "cropped"
                else:
                    status = "invalid_box"
                    bounds = (0, 0, width, height)
            output_rows.append(dict(index=index, **row, original_width=width, original_height=height,
                                    crop_status=status, x1=bounds[0], y1=bounds[1],
                                    x2=bounds[2], y2=bounds[3], detection_ms=detection_ms))
            if (index + 1) % 250 == 0:
                print(index + 1, "/", len(rows), Counter(row["crop_status"] for row in output_rows), flush=True)
    with (args.output / "boxes.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    policy.update(completed_at=datetime.now().isoformat(timespec="seconds"),
                  elapsed_s=perf_counter() - started, n_test=len(rows),
                  status_counts=dict(Counter(row["crop_status"] for row in output_rows)),
                  boxes_sha256=hashlib.sha256((args.output / "boxes.csv").read_bytes()).hexdigest())
    policy_file.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(json.dumps(policy, indent=2), flush=True)


if __name__ == "__main__":
    main()
