"""Drill down by projected size and unmatched predictions on validation only."""
from collections import Counter,defaultdict
import json

from .common import save
from .diagnostics import match,errors,ERRORS,size


def breakdown(rows,cut,imgsz=640):
    detail = defaultdict(Counter)
    projected = defaultdict(Counter)
    for row in rows:
        ht,w = row["shape"]
        linked = {i:row["pred"][j]["confidence"] for j,i in row["pairs"] if i is not None}
        reasons = {(name,i) for name,i,_ in errors(row,cut)}
        for i,g in enumerate(row["gt"]):
            key = g["label"]+"_"+size(g)
            side = (g["area"]*ht*w)**.5*imgsz/max(ht,w)
            band = g["label"]+("_lt8" if side<8 else "_8_16" if side<16 else "_16_32" if side<32 else "_ge32")
            hit = linked.get(i,0)>=cut
            projected[band]["total"] += 1
            projected[band]["hit"] += hit
            d = detail[key]
            d["total"] += 1
            if hit:
                d["hit"] += 1
            elif i in linked:
                d["low_score_match"] += 1
            else:
                d["no_match_at_floor"] += 1
            d["confusion"] += (ERRORS[5],i) in reasons
            d["localization"] += (ERRORS[6],i) in reasons
    return dict(sizes=detail,projected=projected)


if __name__=="__main__":
    import argparse
    from .common import digest
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    path = p.parse_args().cache
    meta = json.loads((path/"metadata.json").read_text(encoding="utf8"))
    if meta["split"]!="val" or digest(path/"predictions.jsonl")!=meta["predictions"]:
        p.error("validation cache required")
    report = json.loads((path/"analysis/report.json").read_text(encoding="utf8"))
    rows = [json.loads(line) for line in (path/"predictions.jsonl").read_text(encoding="utf8").splitlines()]
    for r in rows:
        r["pairs"] = match(r)
    data = breakdown(rows,report["points"]["best_f1"]["threshold"],meta["size"])
    save(path/"analysis/breakdown.json",data)
    print(data)
