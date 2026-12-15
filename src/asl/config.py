"""Nạp, merge, validate config YAML và seed hoá mọi nguồn random.

Spec: docs/specs/06-config-schema.md, docs/specs/07-conventions.md mục 4
"""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Any

import yaml

LOG = logging.getLogger(__name__)

#: Những khoá trong `paths` được resolve thành đường dẫn tuyệt đối.
_PATH_KEYS = ("raw_public", "raw_self", "interim", "processed", "demo", "outputs")


class ConfigError(Exception):
    """Config sai hoặc thiếu key.

    Thông báo phải nói rõ: key nào, giá trị gì, kỳ vọng gì, sửa ở file nào.
    Xem ví dụ ở cuối docs/specs/06-config-schema.md.
    """


class Config:
    """Config đã merge, truy cập bằng dấu chấm: ``cfg.data.img_size``.

    Dict con được bọc lại thành ``Config`` khi truy cập, nên lồng bao nhiêu
    tầng cũng được. List giữ nguyên, trừ list of dict (như ``data.sources``)
    thì từng phần tử cũng được bọc.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        object.__setattr__(self, "raw", raw)

    def __getattr__(self, name: str) -> Any:
        raw = object.__getattribute__(self, "raw")
        if name not in raw:
            raise ConfigError(
                f"config thiếu khoá {name!r}\n"
                f"  các khoá có: {', '.join(sorted(raw)) or '(rỗng)'}\n"
                f"  xem docs/specs/06-config-schema.md"
            )
        return _wrap(raw[name])

    def __contains__(self, name: str) -> bool:
        return name in object.__getattribute__(self, "raw")

    def get(self, name: str, default: Any = None) -> Any:
        raw = object.__getattribute__(self, "raw")
        return _wrap(raw[name]) if name in raw else default

    def to_dict(self) -> dict[str, Any]:
        return object.__getattribute__(self, "raw")

    def __repr__(self) -> str:
        return f"Config({sorted(object.__getattribute__(self, 'raw'))})"


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def project_root() -> Path:
    """Gốc dự án, suy ra từ vị trí file này (src/asl/config.py)."""
    return Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Merge sâu: dict thì merge từng khoá, mọi thứ khác thì ghi đè."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_raw(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Đọc một file YAML và resolve `extends` đệ quy."""
    path = path.resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ConfigError(f"extends tạo vòng lặp tại {path}")
    _seen.add(path)

    if not path.is_file():
        raise ConfigError(f"không tìm thấy file config: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent_name = data.pop("extends", None)
    if parent_name is None:
        return data
    return _deep_merge(_load_raw(path.parent / parent_name, _seen), data)


def _apply_overrides(raw: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Ghi đè theo đường dẫn khoá, ví dụ {"training.epochs": 5}."""
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        node = raw
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                raise ConfigError(f"--set {dotted}: {p!r} không phải một khối config")
            node = node[p]
        if isinstance(value, str):
            value = yaml.safe_load(value)
        node[parts[-1]] = value


def _resolve_paths(raw: dict[str, Any]) -> None:
    """Đưa mọi path về tuyệt đối, tương đối thì tính từ gốc dự án."""
    root = project_root()

    def abspath(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (root / p)

    paths = raw.setdefault("paths", {})
    for key in _PATH_KEYS:
        if key in paths:
            paths[key] = abspath(str(paths[key]))

    for src in raw.get("data", {}).get("sources", []) or []:
        if "root" in src:
            src["root"] = abspath(str(src["root"]))


def validate(cfg: Config) -> None:
    """Kiểm mọi ràng buộc trong docs/specs/06-config-schema.md."""
    data = cfg.data

    classes = data.classes
    if len(classes) != len(set(classes)):
        dupes = sorted({c for c in classes if classes.count(c) > 1})
        raise ConfigError(f"data.classes có nhãn trùng: {dupes}")
    if any(c != c.upper() for c in classes):
        raise ConfigError("data.classes phải viết hoa toàn bộ")

    split = data.split.to_dict()
    total = sum(split.values())
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            f"data.split tổng bằng {total}, phải bằng 1.0\n"
            f"  " + "  ".join(f"{k}={v}" for k, v in split.items()) + "\n"
            f"  sửa trong configs/base.yaml"
        )

    augment = data.augment.to_dict()
    if "vertical_flip" in augment:
        raise ConfigError(
            "data.augment.vertical_flip không được phép\n"
            "  bàn tay lật dọc là tư thế không tồn tại trong ASL\n"
            "  xem docs/specs/01-data-pipeline.md mục 8"
        )
    for name, block in augment.items():
        p = block.get("p") if isinstance(block, dict) else None
        if p is not None and not 0.0 <= p <= 1.0:
            raise ConfigError(f"data.augment.{name}.p = {p}, phải trong [0.0, 1.0]")

    img_size = data.img_size
    if not 32 <= img_size <= 512:
        raise ConfigError(f"data.img_size = {img_size}, phải trong [32, 512]")

    sources = data.sources
    if not sources:
        raise ConfigError("data.sources rỗng, cần ít nhất một nguồn")
    prefixes = [s.prefix for s in sources]
    if len(prefixes) != len(set(prefixes)):
        raise ConfigError(
            f"data.sources có prefix trùng: {prefixes}\n"
            "  prefix dùng để truy vết ảnh về nguồn nên phải đôi một khác nhau"
        )
    names = [s.name for s in sources]
    if len(names) != len(set(names)):
        raise ConfigError(f"data.sources có name trùng: {names}")

    ckpt = cfg.training.checkpoint
    expected = "max" if "accuracy" in ckpt.monitor else "min"
    if ckpt.mode != expected:
        raise ConfigError(
            f"training.checkpoint.mode={ckpt.mode!r} không khớp monitor={ckpt.monitor!r}\n"
            f"  phải là {expected!r}"
        )

    model = cfg.model
    if model.freeze_backbone and not model.pretrained:
        LOG.warning(
            "model.freeze_backbone=true nhưng pretrained=false — "
            "không có backbone pretrain nào để freeze, cờ này vô nghĩa"
        )


def load_config(path: Path | str, overrides: dict[str, Any] | None = None) -> Config:
    """Nạp YAML, resolve `extends`, deep merge, validate, resolve path.

    Args:
        path: File config, ví dụ configs/resnet18_scratch.yaml.
        overrides: Ghi đè từ dòng lệnh, dạng {"training.epochs": 5}.

    Returns:
        Config đã sẵn sàng dùng.

    Raises:
        ConfigError: Khi thiếu key, sai kiểu, hoặc vi phạm ràng buộc.
    """
    raw = _load_raw(Path(path))
    if overrides:
        _apply_overrides(raw, overrides)
    _resolve_paths(raw)
    # Bộ dữ liệu đã chuẩn bị đi kèm kích thước, normalization và chế độ augmentation.
    # Chỉ đọc metadata ở đúng data root đang được chọn.
    preparation = Path(raw["paths"]["interim"]) / "preparation.json"
    if preparation.is_file():
        import json
        prepared = json.loads(preparation.read_text(encoding="utf-8"))
        raw["data"] = _deep_merge(raw["data"], prepared.get("data", {}))
        if overrides:
            _apply_overrides(raw, overrides)
        _resolve_paths(raw)
    cfg = Config(raw)
    validate(cfg)
    return cfg


def require_dirs(cfg: Config, *keys: str) -> None:
    """Báo lỗi sớm và rõ ràng nếu một thư mục đầu vào chưa có."""
    for key in keys:
        p = getattr(cfg.paths, key)
        if not Path(p).is_dir():
            raise ConfigError(
                f"paths.{key} không tồn tại: {p}\n"
                f"  tải dữ liệu về đó, hoặc sửa khối paths trong configs/base.yaml"
            )


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed random, numpy, torch, torch.cuda; bật cuDNN deterministic.

    Gọi ở ĐẦU mọi script, trước khi tạo bất cứ gì. torch là tuỳ chọn ở đây:
    bước chuẩn bị dữ liệu không cần nó, nên thiếu torch cũng không sao.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        LOG.debug("chưa cài torch, bỏ qua phần seed của torch")


def dump_config(cfg: Config, path: Path) -> None:
    """Ghi config đã merge ra YAML, để copy vào outputs/runs/<run_id>/."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, list):
            return [plain(v) for v in value]
        if isinstance(value, Path):
            return str(value).replace("\\", "/")
        return value

    path.write_text(
        yaml.safe_dump(plain(cfg.to_dict()), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    """stdout ở mức INFO, file ở mức DEBUG.

    Spec: docs/specs/07-conventions.md mục 5
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                            datefmt="%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setLevel(level)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        root.addHandler(fh)
