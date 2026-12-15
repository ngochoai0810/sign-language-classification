"""So sánh trước/sau crop bằng cùng best.pth, không train hoặc sửa test gốc."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import _bootstrap  # noqa: F401

import cv2
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader

from asl.data.dataset import ASLDataset
from asl.data.prepare_curated import letterbox
from asl.data.split import manifest_sha256, resolve_manifest_path
from asl.data.transforms import build_eval_tf
from asl.engine.metrics import macro_f1
from asl.inference.predict import load_model_for_inference


MODELS = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def prepare(output, manifest):
    """Lưu bản test thử nghiệm riêng. Ảnh không phát hiện tay được copy nguyên byte."""
    policy = json.loads((output / "crop_policy.json").read_text(encoding="utf-8"))
    assert manifest_sha256(manifest) == policy["manifest_sha256"]
    assert sha(output / "boxes.csv") == policy["boxes_sha256"]
    rows = read_csv(output / "boxes.csv")
    expected = [row for row in read_csv(manifest) if row["split"] == "test"]
    assert len(rows) == len(expected) == policy["n_test"]
    for row, original_row in zip(rows, expected):
        for key in ("path", "src_path", "class", "source", "member"):
            assert row[key] == original_row[key]
        original = resolve_manifest_path(manifest, row["src_path"])
        processed = resolve_manifest_path(manifest, row["path"])
        destination = output / "images/test" / row["class"] / processed.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if row["crop_status"] == "cropped":
            bounds = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            with Image.open(original) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                assert image.size == (int(row["original_width"]), int(row["original_height"]))
                crop = letterbox(image.crop(bounds), 224)
            crop.save(destination, quality=95)
        else:
            shutil.copy2(processed, destination)
            assert sha(processed) == sha(destination)
        row["original_path"] = relative(original, output)
        row["baseline_path"] = relative(processed, output)
        row["src_path"] = relative(original, output)
        row["path"] = relative(destination, output)
    save_csv(output / "crop_manifest.csv", rows)
    counts = Counter((row["source"], row["crop_status"]) for row in rows)
    save_csv(output / "crop_counts.csv", [dict(source=source, status=status, count=count)
                                          for (source, status), count in sorted(counts.items())])
    preview(output, rows)
    print("Prepared", len(rows), "test images", counts, flush=True)


def preview(output, rows):
    """Ảnh minh họa được chọn theo nhãn/tên, trước khi xem kết quả phân loại."""
    for source in sorted({row["source"] for row in rows}):
        examples = []
        for label in ("A", "D", "K", "M", "P", "U"):
            candidates = [row for row in rows if row["source"] == source and row["class"] == label]
            if candidates:
                examples.append(min(candidates, key=lambda row: row["original_path"]))
        fig = Figure(figsize=(14, 11), layout="constrained")
        axes = fig.subplots(3, 4)
        for ax in axes.flat:
            ax.axis("off")
        for index, row in enumerate(examples):
            before, after = list(axes.flat)[2 * index:2 * index + 2]
            with Image.open(output / row["baseline_path"]) as image:
                before.imshow(image.convert("RGB"))
            with Image.open(output / row["path"]) as image:
                after.imshow(image.convert("RGB"))
            before.set_title(f'Nhãn {row["class"]} · trước')
            after.set_title(f'Sau · {row["crop_status"]}')
        fig.suptitle(f'{source}: trước/sau crop · giữ hướng tay, lề 20%\n'
                     'not_detected: giữ nguyên ảnh, vẫn tính vào kết quả', fontsize=15)
        fig.savefig(output / f"crop_preview_{source}.jpg", dpi=125)


@torch.inference_mode()
def predict(model, dataset):
    predictions, confidence = [], []
    for images, _ in DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0):
        scores, labels = model(images.to(model.info["device"])).softmax(1).max(1)
        predictions.extend(labels.cpu().tolist())
        confidence.extend(scores.cpu().tolist())
    return np.asarray(predictions), confidence


def evaluate(output, manifest, results):
    """Tái lập baseline, rồi đo crop; cùng nhãn, thứ tự, normalization và trọng số."""
    policy = json.loads((output / "crop_policy.json").read_text(encoding="utf-8"))
    assert manifest_sha256(manifest) == policy["manifest_sha256"]
    rows = read_csv(output / "crop_manifest.csv")
    index = json.loads((results / "runs.json").read_text(encoding="utf-8"))
    comparisons, per_image, by_class = [], [], []
    checkpoint_hashes = {}
    for name, title in MODELS.items():
        run = results / index[name]
        checkpoint = run / "best.pth"
        checkpoint_hashes[name] = sha(checkpoint)
        model, classes, _ = load_model_for_inference(checkpoint)
        transform = build_eval_tf(model.cfg)
        before = ASLDataset(manifest, "test", classes, transform)
        after = ASLDataset(output / "crop_manifest.csv", "test", classes, transform)
        assert before.labels == after.labels and before.sources == after.sources
        assert len(before) == len(rows) == policy["n_test"]
        y = np.asarray(before.labels)
        baseline, baseline_score = predict(model, before)
        cropped, cropped_score = predict(model, after)
        recorded = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert recorded["split_manifest_sha256"] == policy["manifest_sha256"]
        assert abs(float(np.mean(baseline == y)) - recorded["test_accuracy"]) < 1e-12
        self_mask = np.asarray(before.sources) == "self_collected"
        assert abs(float(np.mean(baseline[self_mask] == y[self_mask])) - recorded["accuracy_self_collected"]) < 1e-12
        correct_before, correct_after = baseline == y, cropped == y
        for source in ["ALL", *sorted(set(before.sources))]:
            mask = np.ones(len(y), dtype=bool) if source == "ALL" else np.asarray(before.sources) == source
            selected = [row for row, use in zip(rows, mask) if use]
            n_cropped = sum(row["crop_status"] == "cropped" for row in selected)
            item = dict(model=name, source=source, n_test=int(mask.sum()),
                        n_cropped=n_cropped, n_fallback=len(selected) - n_cropped,
                        accuracy_before=float(correct_before[mask].mean()),
                        accuracy_after=float(correct_after[mask].mean()),
                        delta_pp=100 * float(correct_after[mask].mean() - correct_before[mask].mean()),
                        macro_f1_before=macro_f1(y[mask], baseline[mask]),
                        macro_f1_after=macro_f1(y[mask], cropped[mask]),
                        fixed=int((~correct_before[mask] & correct_after[mask]).sum()),
                        broken=int((correct_before[mask] & ~correct_after[mask]).sum()),
                        still_wrong=int((~correct_before[mask] & ~correct_after[mask]).sum()))
            comparisons.append(item)
            print(title, source, item, flush=True)
        for label_index, label in enumerate(classes):
            mask = self_mask & (y == label_index)
            if mask.any():
                by_class.append(dict(model=name, label=label, n_test=int(mask.sum()),
                                     correct_before=int(correct_before[mask].sum()),
                                     correct_after=int(correct_after[mask].sum())))
        for i, row in enumerate(rows):
            if row["crop_status"] != "cropped":
                assert baseline[i] == cropped[i], "Fallback phải giữ nguyên dự đoán."
            per_image.append(dict(model=name, label=row["class"], source=row["source"],
                                  filename=Path(row["original_path"]).name,
                                  original_path=row["original_path"], before_path=row["baseline_path"],
                                  after_path=row["path"], crop_status=row["crop_status"],
                                  before_prediction=classes[baseline[i]], before_confidence=baseline_score[i],
                                  after_prediction=classes[cropped[i]], after_confidence=cropped_score[i],
                                  correct_before=bool(correct_before[i]), correct_after=bool(correct_after[i])))
        assert sha(checkpoint) == checkpoint_hashes[name]
        del model, before, after
    save_csv(output / "comparison.csv", comparisons)
    save_csv(output / "predictions.csv", per_image)
    save_csv(output / "self_accuracy_by_class.csv", by_class)
    draw_comparison(output, comparisons)
    review_gallery(output, per_image, comparisons)
    metadata = dict(completed_at=datetime.now().isoformat(timespec="seconds"),
                    experiment="post-hoc test-time crop; not a new training result",
                    manifest_sha256=manifest_sha256(manifest), crop_manifest_sha256=sha(output / "crop_manifest.csv"),
                    checkpoint_sha256=checkpoint_hashes, n_test=len(rows),
                    pretrained_classifiers=False, pretrained_crop_detector=True,
                    trained_again=False, changed_training_data=False,
                    policy="crop_policy.json", baseline_reproduced=True, metrics=comparisons)
    (output / "results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ["# Thử nghiệm crop test sau huấn luyện\n\n",
              "Cùng best.pth, cùng tập test và normalization từ train. Không train lại. "
              "MediaPipe pretrained chỉ tìm vùng tay, đã được người dùng cho phép. "
              "Ảnh không phát hiện tay giữ nguyên và vẫn nằm trong mẫu số.\n\n",
              "| Mô hình | Nguồn test | Số ảnh | Trước (%) | Sau (%) | Chênh lệch điểm % | Sai→đúng | Đúng→sai |\n",
              "|---|---|---:|---:|---:|---:|---:|---:|\n"]
    for row in comparisons:
        report.append(f'| {MODELS[row["model"]]} | {row["source"]} | {row["n_test"]} | '
                      f'{100*row["accuracy_before"]:.2f} | {100*row["accuracy_after"]:.2f} | '
                      f'{row["delta_pp"]:+.2f} | {row["fixed"]} | {row["broken"]} |\n')
    report.append("\nĐây là phân tích sau khi đã xem test. Nếu dùng crop cho pipeline chính, "
                  "cần áp dụng thống nhất train/validation/test, chọn cấu hình bằng validation "
                  "và đánh giá trên một tập test mới độc lập. Kết quả này chưa chứng minh crop + train lại sẽ tốt hơn.\n")
    (output / "README.md").write_text("".join(report), encoding="utf-8")


def draw_comparison(output, comparisons):
    sources = ["self_collected", "asl_alphabet", "ALL"]
    fig = Figure(figsize=(14, 5), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, source in zip(axes, sources):
        rows = [row for row in comparisons if row["source"] == source]
        x = np.arange(2)
        for shift, key, label, color in [(-.17, "accuracy_before", "Trước crop", "#315d9e"),
                                         (.17, "accuracy_after", "Sau crop", "#158276")]:
            bars = ax.bar(x+shift, [100*row[key] for row in rows], .34, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set(xticks=x, xticklabels=[MODELS[row["model"]] for row in rows],
               ylim=(0, 112), ylabel="Accuracy (%)", title=f'{source} · {rows[0]["n_test"]} ảnh')
    axes[0].legend(frameon=False)
    fig.suptitle("Giữ nguyên trọng số · so sánh trước/sau crop vùng tay", fontsize=16)
    fig.savefig(output / "accuracy_before_after.png", dpi=150)


def review_gallery(output, predictions, comparisons):
    # JSON nhỏ, ảnh được đọc từ đường dẫn tương đối khi mở HTML tại máy này.
    page = r'''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>So sánh trước và sau crop bàn tay</title><style>
body{font:16px system-ui;background:#f3f5f7;color:#152332;margin:0}main{max-width:1450px;padding:24px;margin:auto}p{line-height:1.6}
select,button{font:inherit;padding:10px;border:1px solid #bbc5d1;border-radius:6px;background:white;margin:5px}button{cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px;margin-top:20px}.card{background:white;padding:14px;border:1px solid #d9e0e7;border-radius:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}.pair img{width:100%;aspect-ratio:1;object-fit:contain;background:#ddd}h2{font-size:18px}.good{color:#086842}.bad{color:#b02525}.file{font:12px monospace;overflow-wrap:anywhere}table{border-collapse:collapse;background:white}th,td{padding:10px;border:1px solid #cbd2dc}.pager{text-align:center;margin:20px}
</style><main><h1>Trước / sau crop bàn tay</h1>
<p>Cùng trọng số đã train; cùng toàn bộ ảnh test. MediaPipe chỉ tìm khung tay, lề 20%, giữ hướng tay. <b>not_detected</b>: giữ nguyên ảnh, vẫn tính điểm.<br>
Đây là thử nghiệm sau khi đã xem test. Kết quả chính trong notebook được giữ nguyên.</p><div id="summary"></div>
<p>Ảnh trái là đầu vào trước crop, ảnh phải là đầu vào sau crop. Bấm ảnh để xem lớn.</p>
<select id="model"><option value="mobilenet_v2">MobileNetV2</option><option value="resnet18">ResNet-18</option></select>
<select id="source"><option value="self_collected">Ảnh tự thu thập</option><option value="asl_alphabet">Ảnh công khai</option><option value="">Tất cả nguồn</option></select>
<select id="effect"><option value="all">Tất cả kết quả</option><option value="fixed">Sai → đúng</option><option value="broken">Đúng → sai</option><option value="wrong">Sau crop vẫn sai</option><option value="fallback">Không crop được</option></select>
<select id="letter"><option value="">Tất cả chữ</option></select><span id="count"></span>
<div id="grid"></div><div class="pager"><button id="prev">← Trước</button><span id="page"></span><button id="next">Sau →</button></div></main>
<script>const rows=__ROWS__,comparison=__COMPARISON__,titles={resnet18:'ResNet-18',mobilenet_v2:'MobileNetV2'};
const $=id=>document.getElementById(id);let page=0;const size=18;
const table=document.createElement('table');const head=table.insertRow();for(const t of ['Mô hình','Nguồn','Số ảnh','Trước (%)','Sau (%)','Chênh lệch điểm %']){const th=document.createElement('th');th.textContent=t;head.append(th)}
for(const r of comparison){const tr=table.insertRow();for(const value of [titles[r.model],r.source,r.n_test,(100*r.accuracy_before).toFixed(2),(100*r.accuracy_after).toFixed(2),r.delta_pp.toFixed(2)])tr.insertCell().textContent=value}$('summary').append(table);
for(const label of [...new Set(rows.map(r=>r.label))].sort()){const o=document.createElement('option');o.value=label;o.textContent=label;$('letter').append(o)}
function render(){const model=$('model').value,source=$('source').value,effect=$('effect').value,letter=$('letter').value;
 const chosen=rows.filter(r=>r.model===model&&(!source||r.source===source)&&(!letter||r.label===letter)&&
 (effect==='all'||effect==='fixed'&&!r.correct_before&&r.correct_after||effect==='broken'&&r.correct_before&&!r.correct_after||effect==='wrong'&&!r.correct_after||effect==='fallback'&&r.crop_status!=='cropped'));
 const pages=Math.max(1,Math.ceil(chosen.length/size));page=Math.min(page,pages-1);$('grid').replaceChildren();
 for(const r of chosen.slice(page*size,(page+1)*size)){const card=document.createElement('article');card.className='card';const h=document.createElement('h2');h.textContent=`Nhãn ${r.label} · ${r.crop_status}`;card.append(h);const pair=document.createElement('div');pair.className='pair';
  for(const mode of ['before','after']){const column=document.createElement('div');const a=document.createElement('a');a.href=r[mode+'_path'];a.target='_blank';const img=document.createElement('img');img.src=a.href;img.loading='lazy';a.append(img);column.append(a);const label=document.createElement('p');label.className=r['correct_'+mode]?'good':'bad';label.textContent=`${mode==='before'?'Trước':'Sau'}: ${r[mode+'_prediction']} · ${(100*r[mode+'_confidence']).toFixed(1)}%`;column.append(label);pair.append(column)}card.append(pair);
  const file=document.createElement('a');file.className='file';file.textContent=r.filename+' · mở ảnh gốc';file.href=r.original_path;file.target='_blank';card.append(file);$('grid').append(card)}
 $('count').textContent=chosen.length+' ảnh';$('page').textContent=`Trang ${page+1}/${pages}`;$('prev').disabled=page===0;$('next').disabled=page===pages-1}
for(const id of ['model','source','effect','letter'])$(id).onchange=()=>{page=0;render()};$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};render();</script></html>'''
    payload = json.dumps(predictions, ensure_ascii=False).replace("<", "\\u003c")
    (output / "index.html").write_text(page.replace("__ROWS__", payload).replace("__COMPARISON__", json.dumps(comparisons)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "evaluate", "all"], default="all")
    parser.add_argument("--output", type=Path, default=Path("outputs/hand_crop_test"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim/split_manifest.csv"))
    parser.add_argument("--results", type=Path, default=Path("outputs/scratch_comparison_retrain"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.stage in ("prepare", "all"):
        prepare(args.output, args.manifest)
    if args.stage in ("evaluate", "all"):
        evaluate(args.output, args.manifest, args.results)


if __name__ == "__main__":
    main()
