"""Kiểm tra phiên bản đánh giá sau lọc mà không sửa dấu vết lúc train."""
import csv
import hashlib
import json
from pathlib import Path


def training_records_sha256(manifest: Path) -> str:
    """Mã kiểm tra các dòng train/validation, giữ nguyên thứ tự và mọi cột."""
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] != "test"]
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def selected_test_metadata(manifest: Path, training_manifest_sha: str) -> dict:
    """Chỉ chấp nhận thay đổi test có khai báo rõ, còn train/validation giữ nguyên."""
    manifest = Path(manifest)
    prepared = json.loads((manifest.parent / "preparation.json").read_text(encoding="utf-8"))
    info = prepared.get("test_evaluation", {})
    if info.get("kind") != "posthoc_selected_hand_crop" or not info.get("selected_after_predictions"):
        raise ValueError("Bộ test không có khai báo đánh giá sau lọc.")
    if info.get("independent_test") is not False:
        raise ValueError("Bộ test được chọn theo dự đoán phải ghi rõ không độc lập.")
    if info["training_manifest_sha256"] != training_manifest_sha:
        raise ValueError("Checkpoint không thuộc manifest huấn luyện đã lưu trong lịch sử.")
    if training_records_sha256(manifest) != info["training_records_sha256"]:
        raise ValueError("Các dòng train/validation đã đổi; không thể dùng nhánh đánh giá chỉ thay test.")
    current_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if current_sha != prepared["manifest_sha256"]:
        raise ValueError("Manifest hiện tại không khớp preparation.json.")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        test = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    if len(test) != info["n_test"] or sum(row["source"] == "self_collected" for row in test) != info["n_self_collected"]:
        raise ValueError("Số ảnh test không khớp phiên bản đã khai báo.")
    return info
