"""Event metrics only for fully annotated single-source timelines in seconds."""
import argparse
import json
from pathlib import Path


def score(truth, predictions, seconds):
    if seconds<=0 or any(not 0<=a<b<=seconds for a,b in truth):
        raise ValueError("invalid monitoring interval")
    if any(a<end for (_,end),(a,_) in zip(sorted(truth),sorted(truth)[1:])):
        raise ValueError("merge overlapping source events before scoring")
    found = {}
    false = duplicates = 0
    for t in sorted(predictions):
        if not 0<=t<=seconds:
            raise ValueError("alarm outside timeline")
        i = next((i for i,(a,b) in enumerate(truth) if a<=t<b),None)
        if i is None:
            false += 1
        elif i in found:
            duplicates += 1
        else:
            found[i] = t-truth[i][0]
    return dict(recall=len(found)/len(truth) if truth else None,false_per_hour=false*3600/seconds,
                duplicate=duplicates,delays=list(found.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("annotations",type=Path)
    p.add_argument("alarms",type=Path)
    a = p.parse_args()
    data = json.loads(a.annotations.read_text())
    if data.get("fully_annotated") is not True:
        p.error("requires full annotations")
    print(json.dumps(score(data["intervals"],[e["confirmed"] for e in json.loads(a.alarms.read_text())],data["seconds"])))
