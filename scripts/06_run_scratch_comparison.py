"""Train và so sánh hai mô hình ASL tự viết."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from asl.experiment import report_pair, train_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('outputs/scratch_comparison_retrain'))
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()

    runs = train_pair(args.data_root, args.output, args.workers)
    manifest = args.data_root / 'interim' / 'split_manifest.csv'
    report_pair(runs, manifest, args.output)
    print(args.output / 'comparison.csv')


if __name__ == '__main__':
    main()
