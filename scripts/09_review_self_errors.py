"""Xuất ảnh tự thu thập bị đoán sai bằng đúng checkpoint và transform test."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import sys

import _bootstrap  # noqa: F401

import cv2
from matplotlib.figure import Figure
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Subset

from asl.data.dataset import ASLDataset
from asl.data.split import manifest_sha256, resolve_manifest_path
from asl.data.transforms import build_eval_tf
from asl.inference.predict import load_model_for_inference


TITLES = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Ghi UTF-8 có BOM để mở được nhãn và đường dẫn bằng Excel."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def collect_predictions(results: Path, manifest: Path) -> tuple[list[dict], dict]:
    """Dự đoán lại phần self test để xem lỗi, không ghi đè các số đo cũ."""
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        test_rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    indices = [i for i, row in enumerate(test_rows) if row["source"] == "self_collected"]
    selected = [test_rows[i] for i in indices]
    records = []
    for row in selected:
        original = resolve_manifest_path(manifest, row["src_path"])
        records.append(dict(filename=original.name, label=row["class"], member=row["member"],
                            original_path=str(original),
                            processed_path=str(resolve_manifest_path(manifest, row["path"]))))

    runs = json.loads((results / "runs.json").read_text(encoding="utf-8"))
    summary = dict(created_at=datetime.now().isoformat(timespec="seconds"),
                   manifest_sha256=manifest_sha256(manifest), n_test=len(records), models={})
    for name, title in TITLES.items():
        run = results / runs[name]
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        if metrics["split_manifest_sha256"] != summary["manifest_sha256"]:
            raise ValueError("Manifest hiện tại khác lúc đánh giá đã lưu.")
        model, classes, _ = load_model_for_inference(run / "best.pth")
        dataset = ASLDataset(manifest, "test", classes, build_eval_tf(model.cfg))
        if [dataset.paths[i] for i in indices] != [Path(row["processed_path"]) for row in records]:
            raise ValueError("Thứ tự ảnh test không khớp manifest.")
        loader = DataLoader(Subset(dataset, indices), batch_size=16, shuffle=False, num_workers=0)
        offset = 0
        for images, labels in loader:
            scores, predicted = model(images.to(model.info["device"])).softmax(1).max(1)
            for label, prediction, score in zip(labels.tolist(), predicted.tolist(), scores.tolist()):
                row = records[offset]
                assert classes[label] == row["label"]
                row[name + "_prediction"] = classes[prediction]
                row[name + "_confidence"] = score
                row[name + "_correct"] = label == prediction
                offset += 1
        correct = sum(row[name + "_correct"] for row in records)
        if len(records) != metrics["n_self_collected_test"] or abs(correct / len(records) - metrics["accuracy_self_collected"]) > 1e-12:
            raise ValueError(f"Kết quả {name} không tái lập được số đo đã báo cáo.")
        summary["models"][name] = dict(title=title, correct=correct, wrong=len(records) - correct,
                                        accuracy=correct / len(records), epoch=model.info["epoch"])
        print(title, summary["models"][name], flush=True)
        del model, dataset, loader
    summary["wrong_in_both"] = sum(not row["resnet18_correct"] and not row["mobilenet_v2_correct"] for row in records)
    return records, summary


def error_sheet(records: list[dict], name: str, destination: Path, summary: dict) -> None:
    """Minh họa 12 cặp nhầm phổ biến nhất, lấy ảnh đầu theo tên mỗi cặp."""
    wrong = [row for row in records if not row[name + "_correct"]]
    pairs = Counter((row["label"], row[name + "_prediction"]) for row in wrong)
    ordered = sorted(pairs, key=lambda pair: (-pairs[pair], pair))[:12]
    examples = [min((row for row in wrong if (row["label"], row[name + "_prediction"]) == pair),
                    key=lambda row: row["filename"]) for pair in ordered]
    fig = Figure(figsize=(16, 12), layout="constrained")
    axes = fig.subplots(3, 4)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, examples):
        with Image.open(row["original_path"]) as image:
            ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        ax.set_title(f'Nhãn {row["label"]} → đoán {row[name + "_prediction"]} '
                     f'({row[name + "_confidence"]:.1%})', fontsize=13)
        ax.text(.5, -.035, row["filename"], transform=ax.transAxes, ha="center", fontsize=8)
    stats = summary["models"][name]
    fig.suptitle(f'{TITLES[name]} · {stats["wrong"]}/{summary["n_test"]} ảnh tự thu thập bị sai\n'
                 'Minh họa 12 cặp nhầm phổ biến · nhãn là nhãn gốc trong dataset', fontsize=16)
    fig.savefig(destination, dpi=125)


def image_data(path: str) -> str:
    """Ảnh xem được nhúng vào HTML, không cần chạy web server."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((720, 720))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def gallery(records: list[dict], summary: dict, target: Path) -> None:
    """Thư viện toàn bộ ảnh sai, có lọc mô hình, chữ cái và xem ảnh lớn."""
    cards = []
    for row in records:
        if row["resnet18_correct"] and row["mobilenet_v2_correct"]:
            continue
        card = dict(row)
        card["image"] = image_data(row["original_path"])
        cards.append(card)
    payload = json.dumps(cards, ensure_ascii=False).replace("<", "\\u003c")
    summary_json = json.dumps(summary, ensure_ascii=False).replace("<", "\\u003c")
    template = r'''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ảnh tự thu thập bị dự đoán sai</title>
<style>
body{font:16px system-ui;margin:0;background:#f3f5f7;color:#18222e}main{max-width:1440px;margin:auto;padding:24px}
h1{font-size:28px;margin-bottom:10px}p{line-height:1.6}.tools{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:22px 0}
label{display:grid;gap:6px}select,input,button{font:inherit;padding:10px;border:1px solid #bac4cf;border-radius:6px;background:white}
button{cursor:pointer}button:disabled{opacity:.45;cursor:default}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:18px}
.card{background:white;border:1px solid #d9dfe5;border-radius:10px;overflow:hidden}.card img{width:100%;height:260px;object-fit:contain;background:#e4e8ed;cursor:zoom-in}
.caption{padding:14px}.caption h2{margin:0 0 10px;font-size:19px}.prediction{margin:7px 0}.wrong{color:#a12320;font-weight:650}.correct{color:#0d6544}
.file{font:12px monospace;overflow-wrap:anywhere;color:#526171;margin-top:12px}.pager{display:flex;align-items:center;justify-content:center;gap:18px;margin:22px}
dialog{max-width:95vw;max-height:92vh;border:0;border-radius:12px;padding:18px}dialog::backdrop{background:#102030bf}dialog img{max-width:85vw;max-height:65vh;display:block;margin:auto}#detail{line-height:1.8;overflow-wrap:anywhere}
</style><main>
<h1>Ảnh tự thu thập bị dự đoán sai</h1><p id="summary"></p>
<p><b>Nhãn gốc</b> là nhãn thư mục đang dùng trong dataset. Xác suất hiển thị là softmax của dự đoán cao nhất.<br>
Ảnh gốc được hiển thị để xem rõ bàn tay; dự đoán lấy từ ảnh processed 224×224 của đúng tập test. Bấm ảnh để phóng lớn.</p>
<div class="tools">
<label>Lọc lỗi<select id="mode"><option value="any">Ít nhất một mô hình sai</option><option value="resnet18">ResNet-18 sai</option><option value="mobilenet_v2">MobileNetV2 sai</option><option value="both">Cả hai mô hình sai</option></select></label>
<label>Nhãn gốc<select id="letter"><option value="">Tất cả các chữ</option></select></label>
<label>Tên ảnh<input id="search" placeholder="Tìm tên file"></label><span id="count"></span>
</div><div id="grid"></div><div class="pager"><button id="prev">← Trước</button><span id="page"></span><button id="next">Sau →</button></div>
<dialog id="zoom"><button id="close">Đóng</button><img id="large" alt="Ảnh gốc"><div id="detail"></div></dialog>
</main><script>
const rows=__PAYLOAD__, stats=__SUMMARY__;
const $=id=>document.getElementById(id), titles={resnet18:'ResNet-18',mobilenet_v2:'MobileNetV2'};
let page=0;const size=24;
$('summary').textContent=`Test tự thu thập: ${stats.n_test} ảnh. ResNet-18: ${stats.models.resnet18.wrong} ảnh sai. MobileNetV2: ${stats.models.mobilenet_v2.wrong} ảnh sai. Cả hai cùng sai: ${stats.wrong_in_both} ảnh.`;
for(const letter of [...new Set(rows.map(row=>row.label))].sort()){
 const option=document.createElement('option');option.value=letter;option.textContent=letter;$('letter').append(option);
}
function prediction(row,name){
 const line=document.createElement('div');line.className='prediction '+(row[name+'_correct']?'correct':'wrong');
 line.textContent=`${titles[name]}: ${row[name+'_prediction']} · ${(100*row[name+'_confidence']).toFixed(1)}% · ${row[name+'_correct']?'đúng':'sai'}`;return line;
}
function enlarge(row){
 $('large').src=row.image;$('detail').replaceChildren();
 const label=document.createElement('b');label.textContent=`Nhãn gốc: ${row.label} · ${row.filename}`;$('detail').append(label);
 for(const name of Object.keys(titles))$('detail').append(prediction(row,name));
 const path=document.createElement('div');path.className='file';path.textContent=row.original_path;$('detail').append(path);$('zoom').showModal();
}
function render(){
 const mode=$('mode').value,letter=$('letter').value,query=$('search').value.toLowerCase();
 const filtered=rows.filter(row=>(!letter||row.label===letter)&&row.filename.toLowerCase().includes(query)&&
  (mode==='any'||(mode==='both'?!row.resnet18_correct&&!row.mobilenet_v2_correct:!row[mode+'_correct'])));
 const pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.min(page,pages-1);$('grid').replaceChildren();
 for(const row of filtered.slice(page*size,(page+1)*size)){
  const card=document.createElement('article');card.className='card';const img=document.createElement('img');img.src=row.image;img.alt=`Nhãn gốc ${row.label}`;img.loading='lazy';img.onclick=()=>enlarge(row);card.append(img);
  const caption=document.createElement('div');caption.className='caption';const heading=document.createElement('h2');heading.textContent=`Nhãn gốc: ${row.label}`;caption.append(heading);
  for(const name of Object.keys(titles))caption.append(prediction(row,name));
  const file=document.createElement('div');file.className='file';file.textContent=row.filename;caption.append(file);card.append(caption);$('grid').append(card);
 }
 $('count').textContent=`${filtered.length} ảnh khớp bộ lọc`;$('page').textContent=`Trang ${page+1}/${pages}`;$('prev').disabled=page===0;$('next').disabled=page>=pages-1;
}
for(const id of ['mode','letter','search'])$(id).addEventListener('input',()=>{page=0;render()});
$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};$('close').onclick=()=>$('zoom').close();render();
</script></html>'''
    target.write_text(template.replace("__PAYLOAD__", payload).replace("__SUMMARY__", summary_json), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/scratch_comparison_retrain"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim/split_manifest.csv"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    output = args.results / "self_errors"
    output.mkdir(exist_ok=True)
    records, summary = collect_predictions(args.results, args.manifest)
    write_csv(output / "predictions_all.csv", records)
    for name in TITLES:
        write_csv(output / f"errors_{name}.csv", [row for row in records if not row[name + "_correct"]])
        error_sheet(records, name, output / f"errors_{name}.jpg", summary)
    gallery(records, summary, output / "index.html")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", output.resolve(), flush=True)


if __name__ == "__main__":
    main()
