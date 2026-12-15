"""Package the current working code and portable prepared data for Kaggle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def build_bundle(output: Path, data_root: Path):
    output.mkdir(parents=True, exist_ok=True)
    code = output / 'asl_training_code.zip'
    with ZipFile(code, 'w', ZIP_DEFLATED) as archive:
        for directory, pattern in [('src', '*.py'), ('scripts', '*.py'), ('configs', '*.yaml')]:
            for path in sorted((ROOT / directory).rglob(pattern)):
                archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(ROOT / 'requirements.txt', 'requirements.txt')
    manifest = data_root / 'interim/split_manifest.csv'
    with manifest.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Manifest is empty')
    # Preserve relative paths so the same manifest works on Windows and Kaggle Linux.
    images = set()
    for row in rows:
        value = row['path']
        if Path(value).is_absolute() or ':' in value or '\\' in value:
            raise ValueError(f'Manifest must contain portable relative paths: {value}')
        path = (manifest.parent / value).resolve()
        if not path.is_relative_to(data_root.resolve()) or not path.is_file():
            raise ValueError(f'Missing image or path outside data root: {path}')
        images.add(path)
    prepared = output / 'asl_prepared_data.zip'
    with ZipFile(prepared, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        archive.write(manifest, 'interim/split_manifest.csv')
        for filename in ('preparation.json', 'split_manifest_originals.csv',
                         'offline_augmentation.csv', 'raw_inventory.csv', 'counts_by_source.csv',
                         'class_coverage.csv', 'test_crop_policy.json', 'test_crop_boxes.csv',
                         'test_selection.csv', 'test_exclusions.csv'):
            metadata_file = manifest.parent / filename
            if metadata_file.is_file():
                archive.write(metadata_file, f'interim/{filename}')
        # Biểu đồ đi cùng đúng phiên bản dữ liệu để notebook Colab có thể hiển thị.
        report = ROOT / 'outputs/preprocessing_retrain'
        report_metadata = report / 'preparation.json'
        if report_metadata.is_file():
            saved = json.loads(report_metadata.read_text(encoding='utf-8'))
            if saved['manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest():
                for filename in ('counts_by_split.png', 'self_class_coverage.png', 'augmentation_examples.jpg'):
                    figure = report / filename
                    if figure.is_file():
                        archive.write(figure, f'interim/figures/{filename}')
        for index, path in enumerate(sorted(images), start=1):
            archive.write(path, path.relative_to(data_root.resolve()).as_posix())
            if index % 4000 == 0:
                print(f'Packed {index:,}/{len(images):,} images', flush=True)
    metadata = {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                'images': len(images), 'files': {}}
    for path in (code, prepared):
        metadata['files'][path.name] = {
            'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f'{path}: {path.stat().st_size / 1024**2:.1f} MiB', flush=True)
    (output / 'bundle_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/kaggle')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    build_bundle(args.output, args.data_root.resolve())
