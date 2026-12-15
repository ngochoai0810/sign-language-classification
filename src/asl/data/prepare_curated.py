"""Chuẩn bị lại ảnh đã được người dùng chọn trong raw.

Đọc raw hiện có, giữ chia ảnh công khai cũ và chia ảnh tự chụp theo người.
Tạo augmentation offline sau khi chia tập. Chỉ thay processed sau khi kiểm tra.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from asl.config import Config, project_root
from asl.data._common import IMAGE_EXTS

FIELDS = ["path", "src_path", "class", "split", "source", "member",
          "origin_id", "is_augmented", "augmentation_index", "src_sha256"]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(table: Path, path: Path) -> str:
    return Path(os.path.relpath(path, start=table.parent)).as_posix()


def letterbox(image: Image.Image, side: int) -> Image.Image:
    """Giữ toàn bộ ảnh và tỷ lệ, đệm đen để có ảnh RGB hình vuông."""
    contained = ImageOps.contain(image.convert("RGB"), (side, side), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(contained, ((side-contained.width)//2, (side-contained.height)//2))
    return canvas


def augmentation_parameters(origin_id: str, index: int, seed: int) -> dict:
    """Seed gắn với ảnh gốc và số biến thể, độc lập thứ tự xử lý song song."""
    value = hashlib.sha256(f"{seed}/{origin_id}/{index}".encode()).hexdigest()
    rng = random.Random(int(value[:16], 16))
    return dict(angle=rng.uniform(-10, 10), brightness=rng.uniform(.85, 1.15),
                contrast=rng.uniform(.85, 1.15), shift_x=rng.uniform(-.04, .04),
                shift_y=rng.uniform(-.04, .04))


def augment_image(image: Image.Image, params: dict) -> Image.Image:
    """Đổi sáng, tương phản và góc nhẹ. Mở rộng canvas để không cắt ảnh."""
    changed = ImageEnhance.Brightness(image).enhance(params["brightness"])
    changed = ImageEnhance.Contrast(changed).enhance(params["contrast"])
    rotated = changed.rotate(params["angle"], Image.Resampling.BICUBIC,
                             expand=True, fillcolor=(0, 0, 0))
    pad = max(1, round(max(rotated.size)*.05))
    canvas = Image.new("RGB", (rotated.width+2*pad, rotated.height+2*pad))
    dx = max(-pad, min(pad, round(max(rotated.size)*params["shift_x"])))
    dy = max(-pad, min(pad, round(max(rotated.size)*params["shift_y"])))
    canvas.paste(rotated, (pad+dx, pad+dy))
    return canvas


def validate_rows(rows: list[dict], classes: list[str]) -> None:
    """Ảnh gốc và mọi biến thể phải cùng tập, mỗi người tự chụp chỉ có một tập."""
    origins = defaultdict(set)
    people = defaultdict(set)
    for row in rows:
        origins[row["origin_id"]].add(row["split"])
        if row["member"]:
            people[row["source"], row["member"]].add(row["split"])
        if row["is_augmented"] == "1":
            if row["split"] != "train" or row["source"] != "self_collected":
                raise ValueError("Augmentation offline chỉ dành cho ảnh tự thu thập trong train.")
    if any(len(splits) != 1 for splits in origins.values()):
        raise ValueError("Ảnh gốc bị rò rỉ giữa các tập.")
    if any(len(splits) != 1 for splits in people.values()):
        raise ValueError("Một người xuất hiện ở nhiều tập.")
    for split in ("train", "val", "test"):
        actual = {r["class"] for r in rows if r["split"] == split}
        if actual != set(classes):
            raise ValueError(f"Tập {split} thiếu lớp: {sorted(set(classes)-actual)}")


def collect_raw(cfg: Config, previous: list[dict]) -> tuple[list[dict], list[dict]]:
    """Chỉ đọc hai nguồn đang dùng, không lấy lại ảnh đã bị xóa thủ công."""
    sources = cfg.data.sources
    if {s.name for s in sources} != {"asl_alphabet", "self_collected"}:
        raise ValueError("Cấu hình curated cần đúng ASL Alphabet và self_collected.")
    prior_index = read_csv(Path(cfg.paths.raw_self)/"_index.csv")
    people = {Path(r["path"]).name: r.get("member", "") for r in prior_index}
    public_split = {Path(r["path"]).name: r["split"] for r in previous
                    if r["source"] in {"grassknoted", "asl_alphabet"}}
    members = cfg.data.preparation.member_split.to_dict()
    rows = []
    rejected = []
    for source in sources:
        root = Path(source.root)
        if not root.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục raw: {root}")
        for label in cfg.data.classes:
            for path in sorted((root/label).iterdir()) if (root/label).is_dir() else []:
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                    continue
                member = ""
                if source.name == "self_collected":
                    member = people.get(path.name, "")
                    if not member:
                        member = next((m for m in members if path.name.casefold().startswith(m+"_")), "")
                    if member not in members:
                        raise ValueError(f"Chưa biết người chụp của {path}. Bổ sung thông tin người trước khi chia tập.")
                    split = members[member]
                else:
                    # Giữ phân chia công khai cũ để việc cập nhật self không làm đổi test công khai.
                    split = public_split.get(path.name, "")
                    if not split:
                        key = hashlib.sha256(f"{cfg.project.seed}/{label}/{path.name}".encode()).hexdigest()
                        fraction = int(key[:8], 16)/2**32
                        split = "train" if fraction < .7 else ("val" if fraction < .85 else "test")
                rows.append(dict(raw_path=str(path.resolve()), **{
                    "class": label, "split": split, "source": source.name, "member": member}))

    def probe(row):
        row = dict(row)
        path = Path(row["raw_path"])
        try:
            row["src_sha256"] = sha256(path)
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image.load()
            if min(image.size) < cfg.data.clean.min_side:
                raise ValueError("Cạnh ảnh nhỏ hơn kích thước tối thiểu.")
            row["pixel_sha256"] = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            row["width"], row["height"] = image.size
            row["error"] = ""
        except Exception as error:
            row["error"] = str(error)
        return row

    with ThreadPoolExecutor(max_workers=8) as pool:
        probed = list(pool.map(probe, rows))
    by_hash = defaultdict(list)
    for row in probed:
        if row["error"]:
            rejected.append(dict(path=row["raw_path"], reason="unreadable_or_small", detail=row["error"]))
        else:
            by_hash[row["pixel_sha256"]].append(row)
    kept = []
    for group in by_hash.values():
        if len({r["class"] for r in group}) > 1:
            rejected.extend(dict(path=r["raw_path"], reason="cross_label_exact_duplicate",
                                 detail="Cùng pixel xuất hiện dưới nhiều nhãn.") for r in group)
            continue
        # Trùng hoàn toàn chỉ giữ một ảnh. Không áp dụng lọc gần trùng lên bộ đã tự chọn.
        kept.append(group[0])
        rejected.extend(dict(path=r["raw_path"], reason="exact_duplicate",
                             detail=group[0]["raw_path"]) for r in group[1:])
    return sorted(kept, key=lambda r:(r["class"], r["source"], r["raw_path"])), rejected


def prepare_curated(cfg: Config) -> dict:
    """Tạo mới processed theo raw hiện tại và lưu bản cũ ngoài data."""
    data = Path(cfg.paths.processed).resolve().parent
    interim = Path(cfg.paths.interim).resolve()
    processed = Path(cfg.paths.processed).resolve()
    if interim.parent != data or processed.name != "processed":
        raise ValueError("Curated cần interim và processed trong cùng thư mục dữ liệu.")
    side = cfg.data.img_size
    copies = cfg.data.preparation.self_train_copies
    if not isinstance(copies, int) or not 0 <= copies <= 8:
        raise ValueError("self_train_copies phải là số nguyên từ 0 đến 8.")
    previous = read_csv(interim/"split_manifest_originals.csv") or read_csv(interim/"split_manifest.csv")
    raw, rejected = collect_raw(cfg, previous)
    print(f"Raw hợp lệ: {len(raw):,}; không dùng: {len(rejected)}", flush=True)
    token = uuid.uuid4().hex[:8]
    staging = data/f"_prepared_{token}"
    staged_processed, staged_interim = staging/"processed", staging/"interim"
    staged_processed.mkdir(parents=True)
    staged_interim.mkdir()
    manifest = interim/"split_manifest.csv"
    rows, plans, augmentations = [], [], []
    for original in raw:
        path = Path(original["raw_path"])
        origin = original["source"]+"/"+original["src_sha256"]
        stem = (path.stem if original["source"] == "asl_alphabet"
                else f'self_{original["member"]}_{path.stem}')
        for index in range(copies+1 if original["source"] == "self_collected"
                           and original["split"] == "train" else 1):
            name = stem+(f"__aug{index:02d}" if index else "")+".jpg"
            destination = processed/original["split"]/original["class"]/name
            row = dict(path=relative(manifest, destination), src_path=relative(manifest,path),
                       **{k:original[k] for k in ("class","split","source","member")},
                       origin_id=origin, is_augmented=str(int(index>0)),
                       augmentation_index=str(index), src_sha256=original["src_sha256"])
            rows.append(row)
            params = augmentation_parameters(origin,index,cfg.project.seed) if index else None
            plans.append((original, row, staged_processed/destination.relative_to(processed), params))
            if params:
                augmentations.append(dict(path=row["path"], src_path=row["src_path"],
                                          origin_id=origin, **params))
    validate_rows(rows,cfg.data.classes)
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Tên ảnh đầu ra bị trùng.")

    def render(plan):
        original,row,destination,params = plan
        with Image.open(original["raw_path"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if params:
            image = augment_image(image,params)
        image = letterbox(image,side)
        destination.parent.mkdir(parents=True,exist_ok=True)
        image.save(destination,quality=95)
        with Image.open(destination) as saved:
            assert saved.mode == "RGB" and saved.size == (side,side)
            if row["split"] == "train":
                pixels = np.asarray(saved,dtype=np.float64).reshape(-1,3)/255
                return pixels.sum(axis=0),np.square(pixels).sum(axis=0),len(pixels)
        return np.zeros(3),np.zeros(3),0

    total,squared,pixel_count = np.zeros(3),np.zeros(3),0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for done,(values,squares,n) in enumerate(pool.map(render,plans),1):
            total += values
            squared += squares
            pixel_count += n
            if done % 2000 == 0:
                print(f"Đã tạo {done:,}/{len(plans):,} ảnh",flush=True)
    mean = total/pixel_count
    std = np.sqrt(np.maximum(squared/pixel_count-mean**2,0))
    assert np.all(std>0)
    write_csv(staged_interim/"split_manifest.csv",rows,FIELDS)
    originals = [r for r in rows if r["is_augmented"]=="0"]
    write_csv(staged_interim/"split_manifest_originals.csv",originals,FIELDS)
    write_csv(staged_interim/"offline_augmentation.csv",augmentations,
              ["path","src_path","origin_id","angle","brightness","contrast","shift_x","shift_y"])
    inventory_fields = ["raw_path","class","split","source","member","src_sha256","pixel_sha256","width","height"]
    write_csv(staged_interim/"raw_inventory.csv",raw,inventory_fields)
    write_csv(staged_interim/"excluded.csv",rejected,["path","reason","detail"])
    counts = []
    for split in ("train","val","test"):
        for source in ("asl_alphabet","self_collected"):
            group = [r for r in rows if r["split"]==split and r["source"]==source]
            counts.append(dict(split=split,source=source,originals=sum(r["is_augmented"]=="0" for r in group),
                               augmented=sum(r["is_augmented"]=="1" for r in group),total=len(group)))
    write_csv(staged_interim/"counts_by_source.csv",counts,list(counts[0]))
    coverage = []
    for label in cfg.data.classes:
        coverage.append(dict(label=label,**{
            f"{split}_{source}":sum(r["class"]==label and r["split"]==split and r["source"]==source
                                   for r in originals)
            for split in ("train","val","test") for source in ("asl_alphabet","self_collected")}))
    write_csv(staged_interim/"class_coverage.csv",coverage,list(coverage[0]))
    prepared = dict(schema_version=1,manifest_sha256=sha256(staged_interim/"split_manifest.csv"),
                    seed=cfg.project.seed,crop="full_frame",self_train_copies=copies,
                    member_split=cfg.data.preparation.member_split.to_dict(),
                    original_count=len(originals),augmented_count=len(augmentations),
                    processed_count=len(rows),counts=counts,
                    self_missing_classes={split:[r["label"] for r in coverage
                        if r[f"{split}_self_collected"]==0] for split in ("train","val","test")},
                    data=dict(img_size=side,pre_resize_size=side,
                              normalize=dict(mean=mean.tolist(),std=std.tolist()),
                              augment=dict(online_enabled=False)))
    (staged_interim/"preparation.json").write_text(json.dumps(prepared,ensure_ascii=False,indent=2),encoding="utf-8")
    # Kiểm tra raw không đổi trong lúc render, trước khi thay processed đang dùng.
    with ThreadPoolExecutor(max_workers=8) as pool:
        unchanged = list(pool.map(lambda r:sha256(Path(r["raw_path"]))==r["src_sha256"],raw))
    if not all(unchanged):
        raise ValueError("Raw đã thay đổi trong lúc chuẩn bị. Chạy lại để dùng đúng ảnh mới nhất.")
    if len(list(staged_processed.rglob("*.jpg"))) != len(rows):
        raise ValueError("Số file processed không khớp manifest.")
    # Cất processed, manifest và raw index cũ ra ngoài dự án.
    backup_root = project_root().parent/"dataset_archive"
    backup = backup_root/f"before_preprocessing_{token}"
    for target in (processed,interim,backup):
        if not target.is_relative_to(project_root().parent) or target==project_root().parent:
            raise ValueError(f"Đường dẫn ngoài workspace: {target}")
    backup.mkdir(parents=True)
    for source in cfg.data.sources:
        index = Path(source.root)/"_index.csv"
        if index.is_file():
            shutil.copy2(index,backup/f"{source.name}_index.csv")
    for old in (processed,interim):
        if old.exists():
            os.rename(old,backup/old.name)
    os.rename(staged_processed,processed)
    os.rename(staged_interim,interim)
    staging.rmdir()
    for source in cfg.data.sources:
        entries = [dict(path=r["raw_path"],src_path=r["raw_path"],
                        **{k:r[k] for k in ("class","source","member")})
                   for r in raw if r["source"]==source.name]
        write_csv(Path(source.root)/"_index.csv",entries,["path","src_path","class","source","member"])
    prepared["backup"] = str(backup)
    (interim/"preparation.json").write_text(json.dumps(prepared,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(prepared,ensure_ascii=False,indent=2),flush=True)
    return prepared
