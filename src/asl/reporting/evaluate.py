"""Đánh giá một run trên tập test và ghi mọi file của báo cáo.

Spec: docs/specs/04-evaluation.md
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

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


def evaluate_run(run_dir: Path, ckpt_path: Path | None = None,
                 manifest: Path | None = None) -> dict:
    """Chạy test set một lần bằng best.pth, trả về nội dung metrics.json."""
    run_dir = Path(run_dir)
    if (run_dir / "metrics.json").exists():
        LOG.warning("Run này đã được đánh giá. Không chỉnh tham số theo kết quả test.")
    model, class_names, img_size = load_model_for_inference(
        ckpt_path or run_dir / "best.pth")
    cfg, info = model.cfg, model.info

    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    manifest = Path(manifest or Path(cfg.paths.interim) / "split_manifest.csv")
    if not manifest.is_file():
        raise FileNotFoundError(f"không tìm thấy {manifest}\n  truyền --manifest <đường dẫn>")
    sha = manifest_sha256(manifest)
    recorded = run_cfg.get("split_manifest_sha256")
    if recorded and recorded != sha:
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
    confusion.plot_confusion_matrix(y_true, y_pred, class_names,
                                    figures / "confusion_matrix.png", run_dir.name)
    eval_cfg = cfg.get("eval")
    n_top = eval_cfg.n_top_confusions if eval_cfg else 10
    n_grid = eval_cfg.error_grid_size if eval_cfg else 16
    confusion.plot_error_grid(data.paths, y_true, y_pred, class_names,
                              figures / "error_grid.png", n_grid)
    _write_csv(run_dir / "top_confusions.csv",
               confusion.top_confusions(y_true, y_pred, class_names, n_top),
               ["true_class", "pred_class", "count", "pct_of_true_class"])
    by_source = M.metrics_by_source(y_true, y_pred, data.sources, class_names)
    _write_csv(run_dir / "metrics_by_source.csv", by_source,
               ["source", "n_test", "accuracy", "macro_f1"])
    (run_dir / "classification_report.txt").write_text(
        M.classification_report_text(y_true, y_pred, class_names), encoding="utf-8")

    per_class = M.per_class_f1(y_true, y_pred, class_names)
    support = np.bincount(y_true, minlength=len(class_names))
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
        "train_time_s": sum(float(r["epoch_time_s"]) for r in rows),
        "epochs_run": len(rows),
        "split_manifest_sha256": sha,
        "accuracy_self_collected": next(
            (r["accuracy"] for r in by_source if r["source"] == "self_collected"), None),
        "first_epoch_val_acc_80": M.first_epoch_reaching(history, "val_acc", 0.80),
        "generalization_gap": curves.generalization_gap(history, info["epoch"]),
        "per_class_f1": per_class,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
