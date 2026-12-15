"""Chạy và so sánh ResNet-18 và MobileNetV2 tự viết trên cùng dữ liệu ASL."""

import csv
import json
from pathlib import Path

import cv2
import yaml

from asl.config import load_config, project_root
from asl.data.split import manifest_sha256
from asl.engine.trainer import fit
from asl.reporting.compare import check_fair_comparison, write_comparison
from asl.reporting.evaluate import evaluate_run


MODELS = {'resnet18': 'ResNet-18', 'mobilenet_v2': 'MobileNetV2'}


def _find_checkpoint(output: Path, cfg, sha: str) -> Path | None:
    """Tìm mốc cao nhất từ lượt chạy trùng dữ liệu và cấu hình huấn luyện."""
    candidates = []
    expected = cfg.to_dict()
    for run in (output / 'runs').glob(f'{cfg.model.name}_scratch_*'):
        config_path = run / 'config.yaml'
        if not config_path.is_file():
            continue
        saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        if saved.get('manifest_sha256') != sha:
            continue
        sections = ('model', 'project', 'training', 'data')
        if any(saved[section] != expected[section] for section in sections if section != 'data'):
            continue
        if any(saved['data'].get(key) != value for key, value in expected['data'].items()
               if key != 'sources'):
            continue
        candidates.extend(run.glob('epoch_[0-9][0-9].pth'))
    return max(candidates, key=lambda path: (path.name, path.stat().st_mtime), default=None)


def train_pair(data_root: Path, output: Path, workers: int = 0) -> dict[str, Path]:
    """Train lần lượt hai mô hình hoặc tiếp tục từ mốc định kỳ gần nhất."""
    data_root = Path(data_root).resolve()
    output = Path(output).resolve()
    manifest = data_root / 'interim' / 'split_manifest.csv'
    sha = manifest_sha256(manifest)
    # OpenCV dùng một luồng nội bộ để tránh tranh chấp với các DataLoader worker.
    cv2.setNumThreads(1)
    config = project_root() / 'configs' / 'scratch_comparison.yaml'
    runs = {}
    for name in MODELS:
        cfg = load_config(config, {
            'model.name': name,
            'paths.interim': data_root / 'interim',
            'paths.processed': data_root / 'processed',
            'paths.outputs': output,
            'training.num_workers': workers,
        })
        latest = _find_checkpoint(output, cfg, sha)
        final_name = f'epoch_{cfg.training.epochs:02d}.pth'
        if latest and latest.name == final_name:
            runs[name] = latest.parent
        else:
            runs[name] = fit(cfg, resume=latest)
    return runs


def report_pair(runs: dict[str, Path], manifest: Path, output: Path) -> list[dict]:
    """Đo trên test, ghi bảng so sánh và giữ đường dẫn đến từng run."""
    output = Path(output)
    check_fair_comparison(list(runs.values()))
    for run in runs.values():
        with (run / 'history.csv').open(encoding='utf-8', newline='') as handle:
            epochs = [int(row['epoch']) for row in csv.DictReader(handle)]
        if epochs != list(range(1, 21)):
            raise ValueError(f'{run.name} chưa hoàn thành đủ 20 epoch')
    for run in runs.values():
        evaluate_run(run, manifest=manifest)
    return publish_report(runs, output)


def publish_report(runs: dict[str, Path], output: Path) -> list[dict]:
    """Đọc số đo đã lưu và xuất bảng mà không dự đoán lại trên tập test."""
    if set(runs) != set(MODELS):
        raise ValueError('Cần đủ kết quả ResNet-18 và MobileNetV2')
    output = Path(output).resolve()
    rows = []
    manifests = set()
    for name, run in runs.items():
        metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
        if metrics['model_name'] != name or metrics['pretrained']:
            raise ValueError(f'Checkpoint không đúng cấu hình train từ đầu của {name}')
        if metrics['epochs_run'] != 20:
            raise ValueError(f'{run.name} chưa có số đo từ lượt train đủ 20 epoch')
        manifests.add(metrics['split_manifest_sha256'])
        subset_accuracy = metrics['accuracy_self_collected']
        rows.append({
            'Mô hình': MODELS[name],
            'Accuracy test (%)': round(metrics['test_accuracy'] * 100, 4),
            'Macro F1': round(metrics['test_macro_f1'], 6),
            'Số tham số': metrics['n_params_total'],
            'Dung lượng best.pth (MiB)': round(metrics['weights_bytes'] / 1024**2, 4),
            'Dự đoán median (ms/ảnh)': round(metrics['inference_median_ms'], 4),
            'Thời gian train (phút)': round(metrics['train_time_s'] / 60, 4),
            'Accuracy ảnh tự thu thập (%)': (round(subset_accuracy * 100, 4)
                                              if subset_accuracy is not None else None),
            'Số ảnh tự thu thập trong test': metrics['n_self_collected_test'],
            'Epoch tốt nhất': metrics['best_epoch'],
            'Thiết bị train': ', '.join(metrics['training_devices']),
            'Thiết bị đo dự đoán': metrics['inference_device'],
        })
        if metrics.get('selected_after_predictions'):
            rows[-1]['Bộ đánh giá'] = 'Sau crop, đã tuyển chọn theo dự đoán; không độc lập'
            rows[-1]['Số ảnh test'] = metrics['n_test']
    if len(manifests) != 1:
        raise ValueError('Hai kết quả đánh giá phải dùng cùng một manifest')
    output.mkdir(parents=True, exist_ok=True)
    run_index = {name: run.resolve().relative_to(output).as_posix() for name, run in runs.items()}
    (output / 'runs.json').write_text(json.dumps(run_index, indent=2), encoding='utf-8')
    write_comparison(rows, output / 'comparison.md', output / 'comparison.csv')
    if any('Bộ đánh giá' in row for row in rows):
        table = (output / 'comparison.md').read_text(encoding='utf-8')
        (output / 'comparison.md').write_text(
            '**Test sau crop đã tuyển chọn theo lỗi dự đoán; không phải test độc lập.**\n\n' + table,
            encoding='utf-8')
    from asl.reporting.comparison_plots import plot_comparison
    plot_comparison(output)
    return rows
