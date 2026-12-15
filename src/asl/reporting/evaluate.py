"""Đánh giá một run trên tập test và ghi mọi file của báo cáo.

Spec: docs/specs/04-evaluation.md
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from asl.data.dataset import ASLDataset
from asl.data.split import manifest_sha256
from asl.data.transforms import build_eval_tf
from asl.engine import metrics as M
from asl.inference.predict import load_model_for_inference
from asl.reporting import confusion, curves

LOG = logging.getLogger(__name__)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def measure_latency(model, data: ASLDataset, device: str) -> float:
    """Đo median FP32 batch 1, bằng ảnh test đã tiền xử lý và nằm trên thiết bị."""
    indices = np.linspace(0, len(data) - 1, min(50, len(data)), dtype=int)
    images = torch.stack([data[int(index)][0] for index in indices]).to(device)
    gpu = torch.device(device).type == 'cuda'
    for _ in range(10):
        model(images[:1])
    if gpu:
        torch.cuda.synchronize(device)

    measurements = []
    for _ in range(3):
        for image in images:
            start = perf_counter()
            model(image.unsqueeze(0))
            if gpu:
                torch.cuda.synchronize(device)
            measurements.append((perf_counter() - start) * 1000)
    return median(measurements)


def evaluate_run(run_dir: Path, ckpt_path: Path | None = None,
                 manifest: Path | None = None, selected_test: bool = False) -> dict:
    """Chạy test set một lần bằng best.pth, trả về nội dung metrics.json."""
    run_dir = Path(run_dir)
    if (run_dir / "metrics.json").exists():
        LOG.warning("Run này đã được đánh giá. Không chỉnh tham số theo kết quả test.")
    weights_path = Path(ckpt_path or run_dir / "best.pth")
    model, class_names, _ = load_model_for_inference(weights_path)
    cfg, info = model.cfg, model.info

    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    manifest = Path(manifest or Path(cfg.paths.interim) / "split_manifest.csv")
    if not manifest.is_file():
        raise FileNotFoundError(f"không tìm thấy {manifest}\n  truyền --manifest <đường dẫn>")
    sha = manifest_sha256(manifest)
    recorded = run_cfg.get("manifest_sha256")
    evaluation_info = None
    if selected_test:
        from asl.data.evaluation_version import selected_test_metadata
        evaluation_info = selected_test_metadata(manifest, recorded)
    elif recorded and recorded != sha:
        raise ValueError("split_manifest.csv khác với lúc train, không được đánh giá.")

    data = ASLDataset(manifest, "test", class_names, build_eval_tf(cfg))
    preds = []
    with torch.no_grad():
        for images, _ in DataLoader(data, batch_size=cfg.training.batch_size):
            preds += model(images.to(info["device"])).argmax(1).cpu().tolist()
    y_true, y_pred = np.array(data.labels), np.array(preds)

    history = run_dir / "history.csv"
    with history.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    figures = run_dir / "figures"
    curves.plot_curves(history, figures / "curves.png", run_dir.name,
                       info["epoch"], info["val_acc"])
    evaluation_title = (run_dir.name + " · TEST SAU LỌC (không độc lập)"
                        if evaluation_info else run_dir.name)
    confusion.plot_confusion_matrix(y_true, y_pred, class_names,
                                    figures / "confusion_matrix.png", evaluation_title)
    eval_cfg = cfg.get("eval")
    n_top = eval_cfg.n_top_confusions if eval_cfg else 10
    n_grid = eval_cfg.error_grid_size if eval_cfg else 16
    confusion.plot_error_grid(data.paths, y_true, y_pred, class_names,
                              figures / "error_grid.png", n_grid)
    _write_csv(run_dir / "top_confusions.csv",
               confusion.top_confusions(y_true, y_pred, class_names, n_top),
               ["true_class", "pred_class", "count", "pct_of_true_class"])
    by_source = M.metrics_by_source(y_true, y_pred, data.sources, class_names)
    self_collected = next((row for row in by_source if row['source'] == 'self_collected'), None)
    _write_csv(run_dir / "metrics_by_source.csv", by_source,
               ["source", "n_test", "accuracy", "macro_f1"])
    _write_csv(run_dir / "test_predictions.csv", [
        dict(path=str(path), label=class_names[truth], prediction=class_names[prediction], source=source)
        for path, truth, prediction, source in zip(data.paths, y_true, y_pred, data.sources)
    ], ["path", "label", "prediction", "source"])
    (run_dir / "classification_report.txt").write_text(
        M.classification_report_text(y_true, y_pred, class_names), encoding="utf-8")

    per_class = M.per_class_f1(y_true, y_pred, class_names)
    support = np.bincount(y_true, minlength=len(class_names))
    device = info['device']
    hardware = run_dir / 'training_hardware.json'
    result = {
        "run_id": run_dir.name,
        "model_name": cfg.model.name,
        "pretrained": cfg.model.pretrained,
        "best_epoch": info["epoch"],
        "best_val_acc": info["val_acc"],
        "test_accuracy": M.accuracy(y_true, y_pred),
        "test_macro_f1": M.macro_f1(y_true, y_pred),
        "test_weighted_f1": float(np.average(list(per_class.values()), weights=support)),
        "n_params_total": sum(p.numel() for p in model.parameters()),
        "n_params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "weights_bytes": weights_path.stat().st_size,
        "inference_median_ms": measure_latency(model, data, device),
        "inference_device": torch.cuda.get_device_name(device) if device.startswith('cuda') else 'CPU',
        "training_devices": json.loads(hardware.read_text()) if hardware.is_file() else [],
        "train_time_s": sum(float(r["epoch_time_s"]) for r in rows),
        "epochs_run": len(rows),
        "split_manifest_sha256": sha,
        "training_manifest_sha256": recorded,
        "n_test": len(data),
        "evaluation_kind": "posthoc_selected_hand_crop" if evaluation_info else "original_test",
        "independent_test": not bool(evaluation_info),
        "selected_after_predictions": bool(evaluation_info),
        "accuracy_self_collected": self_collected['accuracy'] if self_collected else None,
        "n_self_collected_test": self_collected['n_test'] if self_collected else 0,
        "first_epoch_val_acc_80": M.first_epoch_reaching(history, "val_acc", 0.80),
        "generalization_gap": curves.generalization_gap(history, info["epoch"]),
        "per_class_f1": per_class,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
