"""Thêm src/ vào sys.path. Import ở đầu mọi script trong folder này.

Spec: docs/specs/07-conventions.md mục 7
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
