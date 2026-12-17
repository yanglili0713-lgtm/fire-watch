"""Create diagnostics from immutable Home-fire validation predictions."""
import argparse
import json
from pathlib import Path

from firewatch.common import digest, save
from firewatch.protocol import DATASET, check_inputs
from firewatch.diagnostics import (match, measure, sweep, write_csv, audit_errors,
                                   classification, LABELS, SIZES)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plots(curve,best,cls,out):
    fig,axes = plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    colors = ["#DF5224","#246194","#267C68"]
    def values(key):
        return [m[key] for m in curve]
    axes[0].plot(values("recall"),values("precision"),color=colors[2])
    axes[0].scatter(best["recall"],best["precision"],color=colors[0])
    axes[0].set(xlabel="Recall",ylabel="Precision",title="Micro PR at IoU 0.50")
    for k,color in zip(("fire","smoke","fire_small","smoke_small"),colors+["#7753A4"]):
        axes[1].step(values("background_fpr"),values(k+"_recall"),color=color,label=k,where="post")
    axes[1].set(xlim=(0,.20),xlabel="Background image FPR",ylabel="Recall",title="Low false-alarm region")
    axes[1].legend()
    x = np.arange(3)
    for i,label in enumerate(LABELS):
        axes[2].bar(x-.18+.36*i,[best[label+"_"+s+"_recall"] or 0 for s in SIZES],.36,
                    label=label,color=colors[i])
    axes[2].set(xticks=x,xticklabels=SIZES,title=f"Recall at conf {best['threshold']:.2f}")
    axes[2].legend()
    for ax in axes:
        ax.set_ylim(0,1)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out/"curves.png",dpi=160)
    plt.close(fig)
    if cls:
        fig,ax = plt.subplots(figsize=(6,5),layout="constrained")
        matrix = np.array(cls["matrix"])
        ax.imshow(matrix,cmap="Blues")
        for (i,j),value in np.ndenumerate(matrix):
            ax.text(j,i,str(value),ha="center",va="center",color="white" if value>matrix.max()/2 else "black")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=cls["labels"],yticklabels=cls["labels"],
               xlabel="Predicted",ylabel="Ground truth",title="Scene classification")
        fig.savefig(out/"classification.png",dpi=150)
        plt.close(fig)


def analyze(cache,out):
    check_inputs()
    meta = json.loads((cache/"metadata.json").read_text(encoding="utf8"))
    file = cache/"predictions.jsonl"
    if (meta["split"]!="val" or digest(file)!=meta["predictions"] or
            meta["manifest"]!=digest(DATASET/"manifest.jsonl")):
        raise ValueError("Only unchanged validation inputs are eligible")
    rows = [json.loads(l) for l in file.read_text().splitlines()]
    expected = [json.loads(l)["path"] for l in (DATASET/"manifest.jsonl").read_text().splitlines()
                if json.loads(l)["path"].startswith("val/")]
    if [r["path"] for r in rows]!=expected:
        raise ValueError("incomplete validation")
    for r in rows:
        r["pairs"] = match(r)
    out.mkdir(parents=True)
    curve,selected = sweep(rows)
    best = selected["best_f1"]
    cls = classification(rows,meta["class_counts_train"]) if "classifier" in meta else None
    if cls:
        save(out/"classification.json",cls)
    plots(curve,best,cls,out)
    flat = [{k:v for k,v in m.items() if k!="counts"} for m in curve]
    write_csv(out/"thresholds.csv",flat)
    write_csv(out/"operating_points.csv",[dict(point=k,**flat[round(v["threshold"]*100)-1]) for k,v in selected.items()])
    summary = audit_errors(rows,best["threshold"],out)
    from firewatch.breakdown import breakdown
    detail = breakdown(rows,best["threshold"],meta["size"])
    save(out/"breakdown.json",detail)
    report = dict(metadata=meta,points=selected,error_counts=summary)
    def pct(value):
        return "N/A" if value is None else f"{value:.2%}"
    lines = ["# 验证集检测诊断", "",f"实验 {meta['source']}，共 {len(rows)} 张，mAP50 {meta['map50']:.4f}，mAP50–95 {meta['map50_95']:.4f}。",
             f"最大微平均 F1 对应置信度 {best['threshold']:.2f}，TP {best['tp']}、FP {best['fp']}、FN {best['fn']}。",
             f"微平均 Precision {pct(best['precision'])}，Recall {pct(best['recall'])}，F1 {pct(best['f1'])}。",
             f"无火图火焰误报 {pct(best['no_fire_fpr'])}，无烟图烟雾误报 {pct(best['no_smoke_fpr'])}。",
             "，".join(f"{k} AP50 {v['ap50']:.4f}" for k,v in meta["ap"].items()),
             f"验证集有 {best['background_images']} 张空标注图。预算是样本内约束，不能推断部署误报上限。",
             "", "|口径|阈值|误报张数|背景误报率|火焰召回|烟雾召回|小火焰召回|小烟雾召回|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,m in selected.items():
        recalls = "|".join(pct(m[label+"_recall"]) for label in ("fire","smoke","fire_small","smoke_small"))
        lines.append(f"|{k}|{m['threshold']:.2f}|{m['background_fp_images']}|{m['background_fpr']:.2%}|{recalls}|")
    lines += ["","|类别与尺寸|目标数|命中|低于阈值|最低分数下仍未匹配|","|---|---:|---:|---:|---:|"]
    for k,d in sorted(detail["sizes"].items()):
        lines.append(f"|{k}|{d['total']}|{d['hit']}|{d['low_score_match']}|{d['no_match_at_floor']}|")
    lines += ["","|错误类别|框或配对数|图像数|","|---|---:|---:|"]
    lines += [f"|{k}|{v['events']}|{v['images']}|" for k,v in summary.items()]
    lines += ["","类别混淆、定位和低分匹配是辅助解释，不能与漏检、误检相加。"
              "背景细类留待人工复核。检测诊断仅基于当前权重，不能证明网络结构存在缺陷。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    save(out/"report.json",report)
    print(best,summary,cls)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    analyze(a.cache,a.out or a.cache/"analysis")
