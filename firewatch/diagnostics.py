"""Validation-only selection, deployment metrics, and attributable box-level errors."""
from collections import Counter
import csv
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from .common import save
from .metrics import iou
from .protocol import DATASET

LABELS = ("fire","smoke")
SIZES = ("small","medium","large")
ERRORS = ("小目标火焰漏检","中大目标火焰漏检","小目标烟雾漏检","其他烟雾漏检",
          "正常背景误报","火焰与烟雾类别混淆","定位不准确","低置信度正确检测","非背景误检")


def size(gt):
    return "small" if gt["area"]<.01 else "medium" if gt["area"]<.09 else "large"


def ratio(num,den):
    return num/den if den else None


def write_csv(path,rows,fields=None):
    with path.open("x",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def match(row):
    """Greedy matching is prefix invariant for one common confidence cut."""
    gt = row["gt"]
    available = set(range(len(gt)))
    pairs = []
    for j,p in sorted(enumerate(row["pred"]),key=lambda x:-x[1]["confidence"]):
        overlap,i = max(((iou(p["box"],gt[i]["box"]),i) for i in available
                         if p["label"]==gt[i]["label"]),default=(0,None))
        if overlap>=.5:
            available.remove(i)
            pairs.append((j,i))
        else:
            pairs.append((j,None))
    return pairs


def measure(rows,cut):
    c = Counter()
    for row in rows:
        gt = row["gt"]
        flags = set()
        for g in gt:
            c[g["label"]+"_"+size(g)] += 1
        for j,i in row["pairs"]:
            p = row["pred"][j]
            if p["confidence"]<cut:
                break
            flags.add(p["label"])
            if i is None:
                c["fp"] += 1
            else:
                c["hit_"+gt[i]["label"]+"_"+size(gt[i])] += 1
        if not gt:
            c["background"] += 1
            c["background_fp"] += bool(flags)
        for label in LABELS:
            if not any(g["label"]==label for g in gt):
                c["no_"+label] += 1
                c["no_"+label+"_fp"] += label in flags
    m = {"threshold":cut,"fp":c["fp"]}
    totals = hits = 0
    for label in LABELS:
        n = tp = 0
        for band in SIZES:
            key = label+"_"+band
            n += c[key]
            tp += c["hit_"+key]
            m[key+"_recall"] = ratio(c["hit_"+key],c[key])
        m[label+"_recall"] = ratio(tp,n)
        m[label+"_missed"] = n-tp
        totals += n
        hits += tp
    for key in ("background","no_fire","no_smoke"):
        m[key+"_images"] = c[key]
        m[key+"_fp_images"] = c[key+"_fp"]
        m[key+"_fpr"] = ratio(c[key+"_fp"],c[key])
    m.update(tp=hits,fn=totals-hits,precision=ratio(hits,hits+c["fp"]),recall=ratio(hits,totals),
             f1=ratio(2*hits,totals+hits+c["fp"]),counts=dict(c))
    return m


def sweep(rows):
    curve = [measure(rows,n/100) for n in range(1,101)]
    if any(r["background_fpr"] is None or r["f1"] is None for r in curve):
        raise ValueError("Validation requires positive and negative samples")
    best = max(curve,key=lambda m:(m["f1"],m["threshold"]))
    selected = {"best_f1":best}
    for percent in (1,2,5,10):
        valid = [m for m in curve if m["background_fpr"]<=percent/100]
        if not valid:
            raise ValueError("No feasible threshold for budget")
        selected[f"fpr_{percent}"] = valid[0]
    return curve,selected


def errors(row,cut):
    gt,pred = row["gt"],row["pred"]
    used = set()
    active = set()
    events = []
    for j,i in row["pairs"]:
        if pred[j]["confidence"]>=cut:
            if i is None:
                active.add(j)
                events.append((ERRORS[8] if gt else ERRORS[4],None,j))
            else:
                used.add(i)
        elif i is not None:
            events.append((ERRORS[7],i,j))
    remaining = set(range(len(gt)))-used
    for i in sorted(remaining):
        k = (0 if gt[i]["label"]=="fire" else 2) + int(size(gt[i])!="small")
        events.append((ERRORS[k],i,None))
    # Secondary explanations pair only still-unmatched boxes. Do not change TP/FP/FN.
    candidates = []
    for j in active:
        for i in remaining:
            same = gt[i]["label"]==pred[j]["label"]
            value = iou(gt[i]["box"],pred[j]["box"])
            if (not same and value>=.5) or (same and .1<=value<.5):
                candidates.append((value,i,j,ERRORS[6] if same else ERRORS[5]))
    for value,i,j,reason in sorted(candidates,reverse=True):
        if i in remaining and j in active:
            events.append((reason,i,j))
            remaining.remove(i)
            active.remove(j)
    return events


def audit_errors(rows,cut,out):
    root = out/"errors"
    for name in ERRORS:
        (root/name).mkdir(parents=True)
    summary,review = [],[]
    for row in rows:
        events = errors(row,cut)
        if not events:
            continue
        gt,pred = row["gt"],row["pred"]
        source = DATASET/"images"/row["path"]
        image = cv2.imread(str(DATASET/"images"/row["path"]))
        h,w = image.shape[:2]
        for is_pred,boxes in enumerate([gt,pred]):
            for idx,b in enumerate(boxes):
                if is_pred and b["confidence"]<cut:
                    if not any(kind==ERRORS[7] and j==idx for kind,i,j in events):
                        continue
                color = (70,200,60) if not is_pred else ((0,100,255) if b["confidence"]>=cut else (230,180,30))
                x,y,r,d = [round(v) for v in b["box"]]
                cv2.rectangle(image,(x,y),(r,d),color,2)
                text = ("P" if is_pred else "G")+str(idx)+" "+b["label"]
                if is_pred:
                    text += f" {b['confidence']:.3f}"
                cv2.putText(image,text,(x,max(15,y-4 if is_pred else d-2)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
        by_kind = {}
        for kind,i,j in events:
            entry = (i,j)
            if j is None and pred:
                j = max(range(len(pred)),key=lambda k:iou(gt[i]["box"],pred[k]["box"]))
            if i is None and gt:
                i = max(range(len(gt)),key=lambda k:iou(gt[k]["box"],pred[j]["box"]))
            g = gt[i] if i is not None else None
            p = pred[j] if j is not None else None
            box = p["box"] if p else None
            data = dict(error=kind,source=row["source"],path=row["path"],gt_id=entry[0],pred_id=entry[1],
                        ref_gt=i,ref_pred=j,gt=g["label"] if g else None,pred=p["label"] if p else None,
                        confidence=p["confidence"] if p else None,threshold=cut,
                        iou=iou(g["box"],box) if g and p else None,gt_area=g["area"] if g else None,
                        pred_area=(box[2]-box[0])*(box[3]-box[1])/(w*h) if p else None)
            summary.append(data)
            by_kind.setdefault(kind,[]).append(data)
        for kind,details in by_kind.items():
            prefix = root/kind/source.stem
            copyfile(source,prefix.with_suffix(source.suffix))
            prefix.with_suffix(".overlay.jpg").write_bytes(cv2.imencode(".jpg",image)[1].tobytes())
            save(prefix.with_suffix(".json"),dict(source=row["source"],path=row["path"],gt=gt,pred=pred,events=details))
        if ERRORS[4] in by_kind:
            review.append(dict(source=row["source"],image=f"errors/{ERRORS[4]}/{source.name}",
                               scene="",reviewer="",notes=""))
    if summary:
        write_csv(out/"errors.csv",summary)
    write_csv(out/"manual_review.csv",review,["source","image","scene","reviewer","notes"])
    return {name:dict(events=sum(r["error"]==name for r in summary),
                      images=len({r["source"] for r in summary if r["error"]==name})) for name in ERRORS}


def classification(rows,train_counts):
    classes = sorted(train_counts)
    cm = np.zeros((len(classes),len(classes)),dtype=int)
    for r in rows:
        cm[classes.index(r["category"]),classes.index(r["cls"][0]["label"])] += 1
    result = {}
    for i,label in enumerate(classes):
        tp,n,p = map(int,(cm[i,i],cm[i].sum(),cm[:,i].sum()))
        result[label] = dict(n=n,predicted=p,precision=ratio(tp,p),recall=ratio(tp,n),f1=ratio(2*tp,n+p))
    majority = max(train_counts,key=train_counts.get)
    return dict(labels=classes,matrix=cm.tolist(),per_class=result,top1=float(cm.trace()/cm.sum()),
                majority=majority,majority_top1=result[majority]["n"]/len(rows))
