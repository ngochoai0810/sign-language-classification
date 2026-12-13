"""Kiểm việc lấy mẫu đa dạng lúc ingest, dùng hash giả nên không cần ảnh thật.

Spec: docs/specs/01-data-pipeline.md
"""

import random
from pathlib import Path
from types import SimpleNamespace

from asl.data.clean import hamming
from asl.data.sources import _pick


class _FakeCache:
    def __init__(self, table: dict[Path, int]):
        self.table = table

    def hashes(self, paths):
        return [self.table[p] for p in paths]


def test_fill_from_leftover_skips_duplicates_of_chosen():
    """Ảnh bù từ người khác không được trùng ảnh đã chọn.

    Mỗi người chỉ có 1 ảnh khác nhau (cặp thứ hai cách 1 bit). Quota 2/người
    nên phải bù từ leftover, nhưng leftover toàn là bản gần trùng.
    """
    table = {
        Path("P1_A_1.jpg"): 0x0,
        Path("P1_A_2.jpg"): 0x1,
        Path("P2_A_1.jpg"): 0xFFFF,
        Path("P2_A_2.jpg"): 0xFFFE,
    }
    cfg = SimpleNamespace(data=SimpleNamespace(
        clean=SimpleNamespace(phash_threshold=3)))

    picked = _pick(list(table), 4, cfg, random.Random(0),
                   member_of=lambda name: name.split("_")[0],
                   per_member=True, cache=_FakeCache(table))

    assert len(picked) == 2
    a, b = (table[p] for p in picked)
    assert hamming(a, b) > 3
