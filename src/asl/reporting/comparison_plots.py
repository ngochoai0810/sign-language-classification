"""Biểu đồ so sánh từ các số đo đã lưu, không điền số ước lượng."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(output: Path) -> list[Path]:
    """Đọc comparison.csv, metrics.json và metrics_by_source.csv."""
    output = Path(output)
    with (output/"comparison.csv").open(encoding="utf-8-sig",newline="") as handle:
        rows = list(csv.DictReader(handle))
    runs = json.loads((output/"runs.json").read_text(encoding="utf-8"))
    recorded_metrics = [json.loads((output/relative/"metrics.json").read_text(encoding="utf-8"))
                        for relative in runs.values()]
    selected = any(row.get("selected_after_predictions", False) for row in recorded_metrics)
    evaluation_label = " · selected after predictions (not independent)" if selected else ""
    if len(rows)!=2 or len(runs)!=2:
        raise ValueError("Cần số đo của cả hai mô hình.")
    target = output/"figures"
    target.mkdir(exist_ok=True)
    metrics = [
        ("Accuracy test (%)","Test accuracy","%"),
        ("Macro F1","Macro F1",""),
        ("Số tham số","Parameters","million"),
        ("Dung lượng best.pth (MiB)","Weights size","MiB"),
        ("Dự đoán median (ms/ảnh)","Median FP32 forward · batch 1","ms/image"),
        ("Thời gian train (phút)","Training + validation time","minutes"),
        ("Accuracy ảnh tự thu thập (%)","Self-collected test accuracy","%"),
    ]
    colors = ["#315d9e","#158276"]
    labels = [r["Mô hình"] for r in rows]
    fig,axes = plt.subplots(3,3,figsize=(15,12),layout="constrained")
    for ax,(column,title,unit) in zip(axes.flat,metrics):
        values = [float(row[column]) for row in rows]
        if column=="Số tham số":
            values = [v/1e6 for v in values]
        ax.bar(labels,values,color=colors,width=.6)
        maximum = max(values)
        ax.set_ylim(0,maximum*1.22 if maximum else 1)
        ax.set(title=title,ylabel=unit)
        ax.spines[["top","right"]].set_visible(False)
        for i,value in enumerate(values):
            ax.text(i,value+maximum*.025,f"{value:.4f}" if column=="Macro F1" else f"{value:.2f}",
                    ha="center",fontsize=10)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    axes.flat[-1].text(0,.7,
        "All values are measured on the same test set.\n"
        "Latency excludes preprocessing and file loading.\n"
        "Training time includes validation per epoch.\n" +
        ("Test samples selected using known predictions." if selected else ""),
        transform=axes.flat[-1].transAxes,va="top",fontsize=11)
    fig.suptitle("ResNet-18 vs MobileNetV2 · trained from scratch" + evaluation_label,fontsize=14)
    comparison = target/"model_comparison.png"
    fig.savefig(comparison,dpi=165)
    plt.close(fig)
    sources={}
    f1={}
    for name,relative in runs.items():
        run = output/relative
        with (run/"metrics_by_source.csv").open(encoding="utf-8-sig",newline="") as handle:
            sources[name] = {r["source"]:r for r in csv.DictReader(handle)}
        f1[name] = json.loads((run/"metrics.json").read_text(encoding="utf-8"))["per_class_f1"]
    keys = ["asl_alphabet","self_collected","ALL"]
    fig,ax = plt.subplots(figsize=(10,5),layout="constrained")
    x=np.arange(len(keys))
    for i,(name,title) in enumerate((("resnet18","ResNet-18"),("mobilenet_v2","MobileNetV2"))):
        values=[100*float(sources[name][key]["accuracy"]) for key in keys]
        bars=ax.bar(x+(i-.5)*.32,values,.32,label=title,color=colors[i])
        ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=["ASL Alphabet","Self-collected","All test images"],
           ylabel="Accuracy (%)",ylim=(0,114),title="Accuracy by test source" + evaluation_label)
    ax.legend(frameon=False)
    by_source=target/"accuracy_by_source.png"
    fig.savefig(by_source,dpi=165)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(14,5),layout="constrained")
    labels=sorted(f1["resnet18"])
    for name,title,color in [("resnet18","ResNet-18",colors[0]),("mobilenet_v2","MobileNetV2",colors[1])]:
        ax.plot(labels,[f1[name][label] for label in labels],marker="o",label=title,color=color)
    ax.set(title="Per-class F1 on the current test set" + evaluation_label,ylabel="F1",ylim=(0,1.06))
    ax.legend(frameon=False,ncol=2)
    per_class=target/"per_class_f1.png"
    fig.savefig(per_class,dpi=165)
    plt.close(fig)
    return [comparison,by_source,per_class,*plot_individual_metrics(output)]


def plot_individual_metrics(output: Path) -> list[Path]:
    """Xuất bảy hình riêng, lấy trực tiếp số đo từ comparison.csv."""
    output = Path(output)
    with (output / "comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2:
        raise ValueError("Cần số đo của hai mô hình để vẽ so sánh.")
    def decimal(value, places=4):
        return f"{value:.{places}f}".replace(".", ",")
    specifications = [
        ("Accuracy test (%)", "Accuracy trên test hiện tại", "Accuracy (%)", "compare_accuracy.png", 1, lambda v: decimal(v)+"%", True),
        ("Macro F1", "Macro F1 trên test hiện tại", "Macro F1", "compare_macro_f1.png", 1, lambda v: decimal(v,6), True),
        ("Số tham số", "Số tham số của mô hình", "Triệu tham số", "compare_parameters.png", 1e6, lambda v: f"{int(v):,}".replace(",","."), False),
        ("Dung lượng best.pth (MiB)", "Dung lượng file trọng số best.pth", "Dung lượng (MiB)", "compare_weights_size.png", 1, lambda v: decimal(v)+" MiB", False),
        ("Dự đoán median (ms/ảnh)", "Thời gian dự đoán · forward FP32, batch 1", "Median (ms/ảnh)", "compare_inference_time.png", 1, lambda v: decimal(v)+" ms", False),
        ("Thời gian train (phút)", "Thời gian huấn luyện và validation · 20 epoch", "Thời gian (phút)", "compare_training_time.png", 1, lambda v: decimal(v)+" phút", False),
        ("Accuracy ảnh tự thu thập (%)", "Accuracy trên ảnh tự thu thập hiện tại", "Accuracy (%)", "compare_self_accuracy.png", 1, lambda v: decimal(v)+"%", True),
    ]
    target = output / "figures"
    target.mkdir(exist_ok=True)
    written = []
    for column, title, unit, filename, scale, formatter, higher in specifications:
        raw = [float(row[column]) for row in rows]
        values = [value/scale for value in raw]
        fig, ax = plt.subplots(figsize=(9, 5.4))
        fig.subplots_adjust(left=.12, right=.97, top=.83, bottom=.24)
        bars = ax.bar([row["Mô hình"] for row in rows], values, color=["#315d9e", "#158276"], width=.55)
        ax.set_ylim(0, max(values)*1.24)
        ax.set_ylabel(unit)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        for bar, original in zip(bars, raw):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(values)*.035,
                    formatter(original), ha="center", fontsize=13, fontweight="bold")
        fig.suptitle(title, fontsize=16, y=.96)
        ax.set_title("Cao hơn tốt hơn" if higher else "Thấp hơn tiết kiệm tài nguyên/thời gian hơn", fontsize=10, pad=12)
        if column in ("Accuracy test (%)", "Macro F1", "Accuracy ảnh tự thu thập (%)"):
            n = rows[0].get("Số ảnh tự thu thập trong test") if column.startswith("Accuracy ảnh") else rows[0].get("Số ảnh test")
            selected = "Bộ test đã tuyển chọn theo dự đoán; không độc lập." if rows[0].get("Bộ đánh giá") else ""
            note = f"Số ảnh: {n}. {selected}"
        elif column.startswith("Dự đoán"):
            note = "GTX 1650 · không gồm đọc ảnh, MediaPipe, crop, normalize và hiển thị."
        elif column.startswith("Thời gian train"):
            note = "GTX 1650 · gồm train và validation của lượt huấn luyện gốc."
        else:
            note = "Đếm tham số từ mô hình; dung lượng lấy từ file trọng số thực tế."
        fig.text(.5, .09, note, ha="center", fontsize=10, wrap=True)
        fig.text(.5, .035, "Nguồn: outputs/scratch_comparison_retrain/comparison.csv", ha="center", fontsize=9, color="#536171")
        path = target / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
    return written
