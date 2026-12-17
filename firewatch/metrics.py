from collections import Counter


def iou(a,b):
    x,y,w,h = a
    l,t,r,d = b
    inter = max(0,min(w,r)-max(x,l))*max(0,min(h,d)-max(y,t))
    return inter/max(1e-12,(w-x)*(h-y)+(r-l)*(d-t)-inter)


def metrics(records,thresholds):
    c = Counter()
    for targets,rows in records:
        rows = [r for r in rows if r["confidence"] >= thresholds[r["label"]]]
        if not targets:
            c["background"] += 1
            c["alarmed"] += bool(rows)
        unmatched = set(range(len(targets)))
        for label,box,small in targets:
            c[label] += 1
            c["small"] += small
        for r in sorted(rows,key=lambda d:-d["confidence"]):
            score,i = max(((iou(r["box"],targets[j][1]),j) for j in unmatched
                         if targets[j][0]==r["label"]), default=(0,None))
            if score >= .5:
                unmatched.remove(i)
                c["tp"] += 1
                c["tp_"+r["label"]] += 1
                c["tp_small"] += targets[i][2]
            else:
                c["fp"] += 1
        c["fn"] += len(unmatched)
    p = c["tp"]/max(1,c["tp"]+c["fp"])
    r = c["tp"]/max(1,c["tp"]+c["fn"])
    return dict(confidence=thresholds,precision=p,recall=r,f1=2*p*r/max(p+r,1e-12),
                false_positive=c["fp"],missed=c["fn"],background_fpr=c["alarmed"]/max(1,c["background"]),
                counts=dict(c), **{k+"_recall":c["tp_"+k]/c[k] if c[k] else None for k in ("fire","smoke","small")})


def calibrate(records,target=.05):
    if not any(not gt for gt,_ in records):
        raise ValueError("No negative images")
    for i in range(1,102):
        m = metrics(records,dict.fromkeys(("fire","smoke"),i/100))
        if m["background_fpr"]<=target:
            return m
