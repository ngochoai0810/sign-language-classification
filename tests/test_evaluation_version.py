import csv
import hashlib
import json

import pytest

from asl.data.evaluation_version import selected_test_metadata, training_records_sha256


def prepared_selection(tmp_path):
    manifest = tmp_path / "split_manifest.csv"
    rows = [dict(path="train.jpg", split="train", source="self_collected", **{"class":"A"}),
            dict(path="val.jpg", split="val", source="self_collected", **{"class":"A"}),
            dict(path="test.jpg", split="test", source="self_collected", **{"class":"A"})]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = dict(kind="posthoc_selected_hand_crop", selected_after_predictions=True,
                independent_test=False, training_manifest_sha256="original-training-manifest",
                training_records_sha256=training_records_sha256(manifest), n_test=1, n_self_collected=1)
    metadata = dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), test_evaluation=info)
    (tmp_path / "preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
    return manifest, metadata


def test_declared_selected_evaluation_keeps_training_identity(tmp_path):
    manifest, _ = prepared_selection(tmp_path)
    info = selected_test_metadata(manifest, "original-training-manifest")
    assert info["independent_test"] is False
    with pytest.raises(ValueError, match="Checkpoint"):
        selected_test_metadata(manifest, "different-training-manifest")


def test_selected_evaluation_rejects_changed_training_rows(tmp_path):
    manifest, metadata = prepared_selection(tmp_path)
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("train.jpg", "changed.jpg"), encoding="utf-8")
    metadata["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (tmp_path / "preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="train/validation"):
        selected_test_metadata(manifest, "original-training-manifest")


def test_selected_evaluation_cannot_claim_independent_test(tmp_path):
    manifest, metadata = prepared_selection(tmp_path)
    metadata["test_evaluation"]["independent_test"] = True
    (tmp_path / "preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="không độc lập"):
        selected_test_metadata(manifest, "original-training-manifest")
