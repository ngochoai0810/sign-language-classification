"""Đánh giá một run trên tập test và sinh mọi hình, bảng cho báo cáo.

Đây là phần logic của scripts/03_evaluate.py (script chỉ là CLI mỏng).

Test set chạy ĐÚNG MỘT LẦN, dùng best.pth. Không xem kết quả test rồi quay lại
chỉnh hyperparameter - đó là việc của validation.

Spec: docs/specs/04-evaluation.md
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from asl.config import load_config, set_seed
from asl.data.dataset import ASLDataset
from asl.engine import metrics as M
from asl.inference.predict import load_model_for_inference, pick_device
from asl.models import registry
from asl.reporting.confusion import (plot_confusion_matrix, plot_error_grid,
                                     top_confusions, write_top_confusions_csv)
from asl.reporting.curves import generalization_gap, plot_curves

logger = logging.getLogger(__name__)

SELF_SOURCE = "self_collected"
CONVERGENCE_THRESHOLD = 0.80


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_image_path(raw: str, processed_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    return processed_root / p


@torch.no_grad()
def _run_test(model, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Một lượt duy nhất qua test set. Trả về (y_true, y_pred)."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        ps.append(logits.argmax(dim=1).cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def evaluate_run(run_dir: Path, ckpt_path: Path | None = None,
                 config_path: Path | None = None,
                 device: str | None = None) -> dict:
    """Đánh giá best.pth của một run trên test set, ghi mọi output vào run_dir.

    Sinh ra trong run_dir/:
        figures/curves.png, figures/confusion_matrix.png, figures/error_grid.png,
        classification_report.txt, metrics.json, metrics_by_source.csv,
        top_confusions.csv

    Args:
        run_dir: outputs/runs/<run_id>.
        ckpt_path: Mặc định run_dir/best.pth.
        config_path: Nếu có, dùng config này (cho đường dẫn dữ liệu của máy
            hiện tại) thay vì cfg lưu trong checkpoint. Hữu ích khi train trên
            Colab và đánh giá trên máy khác.
        device: cuda hoặc cpu, mặc định tự chọn.

    Returns:
        Nội dung của metrics.json.
    """
    run_dir = Path(run_dir)
    run_id = run_dir.name
    ckpt_path = Path(ckpt_path) if ckpt_path else run_dir / "best.pth"
    history_path = run_dir / "history.csv"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"không có folder run {run_dir}")
    if not history_path.exists():
        raise FileNotFoundError(f"không tìm thấy {history_path}\n"
                                f"  run chưa train xong, hoặc sai --run")

    if (run_dir / "metrics.json").exists():
        logger.warning("%s đã có metrics.json: test set đã được chấm trước đó. "
                       "Chạy lại để dựng lại hình thì được, nhưng KHÔNG chỉnh "
                       "hyperparameter dựa trên kết quả test.", run_id)

    device = pick_device(device)
    model, class_names, img_size = load_model_for_inference(ckpt_path, device)
    cfg = load_config(Path(config_path)) if config_path else model.asl_cfg
    set_seed(cfg.project.seed)
    if list(cfg.data.classes) != class_names:
        raise ValueError(
            f"class trong config ({list(cfg.data.classes)}) lệch với "
            f"checkpoint ({class_names}); đánh giá sẽ gán nhãn sai")

    manifest_path = Path(cfg.paths.interim) / "split_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"không tìm thấy {manifest_path}\n"
            f"  chạy trước: python scripts/01_prepare_data.py --config <cfg>")
    manifest = pd.read_csv(manifest_path)
    test_rows = manifest[manifest["split"] == "test"].reset_index(drop=True)
    if test_rows.empty:
        raise ValueError(f"{manifest_path} không có dòng split == 'test'")

    ds = ASLDataset(manifest_path, "test", class_names, model.asl_eval_tf)
    if len(ds) != len(test_rows):
        raise ValueError(f"ASLDataset có {len(ds)} ảnh test nhưng manifest có "
                         f"{len(test_rows)}")
    ds_sources = getattr(ds, "sources", None)
    if ds_sources is not None and list(ds_sources) != test_rows["source"].tolist():
        raise ValueError("thứ tự ảnh của ASLDataset khác thứ tự trong manifest; "
                         "nguồn và đường dẫn sẽ bị gán lệch")
    loader = DataLoader(ds, batch_size=int(cfg.training.batch_size), shuffle=False,
                        num_workers=int(cfg.training.num_workers),
                        pin_memory=device.startswith("cuda"))

    logger.info("chấm test set: %d ảnh (một lần duy nhất)", len(ds))
    y_true, y_pred = _run_test(model, loader, device)
    sources = test_rows["source"].tolist()
    paths = [_resolve_image_path(p, Path(cfg.paths.processed))
             for p in test_rows["path"]]

    info = model.asl_info
    best_epoch, best_val_acc = int(info["epoch"]), float(info["val_acc"])
    fig_dir = run_dir / "figures"

    plot_curves(history_path, fig_dir / "curves.png", run_id, best_epoch,
                best_val_acc)
    plot_confusion_matrix(y_true, y_pred, class_names,
                          fig_dir / "confusion_matrix.png", run_id)
    plot_error_grid(paths, y_true, y_pred, class_names,
                    fig_dir / "error_grid.png",
                    n=int(cfg.eval.error_grid_size))
    (run_dir / "classification_report.txt").write_text(
        M.classification_report_text(y_true, y_pred, class_names),
        encoding="utf-8")
    by_source = M.metrics_by_source(y_true, y_pred, sources, class_names,
                                    out_path=run_dir / "metrics_by_source.csv")
    write_top_confusions_csv(
        top_confusions(y_true, y_pred, class_names,
                       n=int(cfg.eval.n_top_confusions)),
        run_dir / "top_confusions.csv")

    history = M.read_history(history_path)
    n_total, n_trainable = registry.count_parameters(model)
    self_row = next((r for r in by_source if r["source"] == SELF_SOURCE), None)
    result = {
        "run_id": run_id,
        "model_name": cfg.model.name,
        "pretrained": bool(cfg.model.pretrained),
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_accuracy": M.accuracy(y_true, y_pred),
        "test_macro_f1": M.macro_f1(y_true, y_pred),
        "test_weighted_f1": M.weighted_f1(y_true, y_pred),
        "test_acc_self_collected": self_row["accuracy"] if self_row else None,
        "first_epoch_val_acc_ge_80": M.first_epoch_reaching(
            history_path, "val_acc", CONVERGENCE_THRESHOLD),
        "generalization_gap": generalization_gap(history_path, best_epoch),
        "n_params_total": n_total,
        "n_params_trainable": n_trainable,
        "train_time_s": float(sum(r.get("epoch_time_s", 0.0) for r in history)),
        "epochs_run": len(history),
        "n_test": int(len(y_true)),
        "split_manifest_sha256": sha256_file(manifest_path),
        "per_class_f1": M.per_class_f1(y_true, y_pred, class_names),
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("%s | test_acc=%.4f | macro_f1=%.4f | best_epoch=%d",
                run_id, result["test_accuracy"], result["test_macro_f1"],
                best_epoch)
    return result
