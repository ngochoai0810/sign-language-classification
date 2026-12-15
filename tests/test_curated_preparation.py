"""Kiểm tra chia người, augmentation offline, normalization và giữ dữ liệu cũ."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from asl.config import load_config
from asl.data import prepare_curated as preparation
from asl.data.dataset import build_dataloaders
from asl.data.split import resize_manifest, resolve_manifest_path
from asl.data.transforms import build_eval_tf, build_train_tf, compute_train_stats
from asl.inference.predict import _read_rgb


def make_curated(tmp_path, monkeypatch):
    root = tmp_path/"project"
    monkeypatch.setattr(preparation,"project_root",lambda: root)
    public, own = root/"data/raw/public/asl_alphabet",root/"data/raw/self_collected"
    interim, processed = root/"data/interim",root/"data/processed"
    interim.mkdir(parents=True)
    processed.mkdir()
    (processed/"old.txt").write_text("previous dataset")
    old = []
    people = []
    color = 20
    for label in ("A","B"):
        for i,split in enumerate(("train","val","test")):
            path = public/label/f"pub1_{label}_{i}.png"
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new("RGB",(96,80),(color,color+5,color+10)).save(path)
            old.append(dict(path=f"../processed/{split}/{label}/{path.name}",
                            src_path=str(path),**{"class":label,"split":split,
                            "source":"grassknoted","member":""}))
            color += 10
        for member in ("thuanbui","thanh","lenovo"):
            path = own/label/f"{member}_1.png"
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new("RGB",(96,80),(color,color+5,color+10)).save(path)
            people.append(dict(path=str(path),src_path=str(path),**{
                "class":label,"source":"self_collected","member":member}))
            color += 10
    preparation.write_csv(own/"_index.csv",people,list(people[0]))
    preparation.write_csv(interim/"split_manifest.csv",old,list(old[0]))
    overrides = {
        "paths.raw_self":str(own),"paths.raw_public":str(public.parent),
        "paths.interim":str(interim),"paths.processed":str(processed),
        "data.classes":["A","B"],"data.img_size":64,"data.pre_resize_size":64,
        "data.sources":[
            dict(name="asl_alphabet",adapter="grassknoted",root=str(public),prefix="pub1_",n_per_class=None),
            dict(name="self_collected",adapter="imagefolder",root=str(own),prefix="self_",n_per_class=None)],
        "training.num_workers":0,"training.batch_size":2,
    }
    return load_config("configs/base.yaml",overrides),overrides


def test_offline_preparation_keeps_people_separate_and_preserves_raw(tmp_path,monkeypatch):
    cfg,overrides = make_curated(tmp_path,monkeypatch)
    hashes = {p:preparation.sha256(p) for p in cfg.paths.raw_self.rglob("*.png")}
    summary = preparation.prepare_curated(cfg)
    assert summary["original_count"]==12
    assert summary["augmented_count"]==6
    assert summary["processed_count"]==18
    assert (Path(summary["backup"])/"processed/old.txt").read_text()=="previous dataset"
    assert all(preparation.sha256(p)==h for p,h in hashes.items())
    manifest = cfg.paths.interim/"split_manifest.csv"
    rows = preparation.read_csv(manifest)
    preparation.validate_rows(rows,["A","B"])
    assert {r["member"] for r in rows if r["source"]=="self_collected" and r["split"]=="train"}=={"thuanbui"}
    assert all(r["split"]=="train" and r["source"]=="self_collected" for r in rows if r["is_augmented"]=="1")
    for row in rows:
        with Image.open(resolve_manifest_path(manifest,row["path"])) as image:
            assert image.size==(64,64) and image.mode=="RGB"
            if row["is_augmented"]=="0":
                expected = np.asarray(image).copy()
                actual = _read_rgb(resolve_manifest_path(manifest,row["src_path"]),64,curated=True)
                np.testing.assert_array_equal(actual,expected)
    counts,mean,std = compute_train_stats(manifest)
    assert sum(counts.values())==10
    np.testing.assert_allclose(mean,summary["data"]["normalize"]["mean"],atol=1e-12)
    np.testing.assert_allclose(std,summary["data"]["normalize"]["std"],atol=1e-12)
    # Metadata được nạp lại qua config để train và predict dùng cùng mean/std.
    loaded = load_config("configs/base.yaml",overrides)
    np.testing.assert_allclose(loaded.data.normalize.mean,mean)
    loaders = build_dataloaders(loaded)
    assert {k:len(v.dataset) for k,v in loaders.items()}=={"train":10,"val":4,"test":4}
    dataset = loaders["train"].dataset
    assert torch.equal(dataset[0][0],dataset[0][0])
    # Không được âm thầm làm mất augmentation nếu người dùng gọi --resize-only.
    with pytest.raises(ValueError,match="augmentation offline"):
        resize_manifest(manifest,cfg.paths.processed,64)


def test_validation_rejects_augmented_test_and_origin_leakage():
    base = dict(origin_id="a",source="self_collected",member="one",split="train",
                is_augmented="0",**{"class":"A"})
    with pytest.raises(ValueError,match="rò rỉ"):
        preparation.validate_rows([base,{**base,"split":"test"}],["A"])
    with pytest.raises(ValueError,match="chỉ dành"):
        preparation.validate_rows([{**base,"split":"test","is_augmented":"1"}],["A"])


def test_unknown_member_fails_before_replacing_processed(tmp_path,monkeypatch):
    cfg,_ = make_curated(tmp_path,monkeypatch)
    Image.new("RGB",(96,80),"red").save(cfg.paths.raw_self/"A/unknown_1.png")
    with pytest.raises(ValueError,match="Chưa biết người"):
        preparation.prepare_curated(cfg)
    assert (cfg.paths.processed/"old.txt").read_text()=="previous dataset"


def test_offline_image_is_reproducible_and_online_transform_is_deterministic():
    image = Image.fromarray(np.random.default_rng(12).integers(0,256,(80,120,3),dtype=np.uint8))
    params = preparation.augmentation_parameters("test",1,42)
    a = preparation.augment_image(image,params)
    b = preparation.augment_image(image,preparation.augmentation_parameters("test",1,42))
    assert a.tobytes()==b.tobytes()
    cfg = load_config("configs/base.yaml",{"data.augment.online_enabled":False})
    train,eval_tf = build_train_tf(cfg),build_eval_tf(cfg)
    pixels = np.asarray(image)
    assert torch.equal(train(image=pixels)["image"],eval_tf(image=pixels)["image"])
