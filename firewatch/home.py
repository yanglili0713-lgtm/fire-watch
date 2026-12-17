"""Inspect Home-fire v1.0.0 and materialize the same split on Windows and Linux."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from .audit import clean
from .common import ROOT, save

DATA = ROOT/"01_dataset"
DEST = DATA/"home"
SPLITS = {"test":1300, "val":1300, "train":3900}
NAMES = {0:"fire", 1:"smoke"}
CONFIG = dict(names=NAMES, **{s:f"images/{s}" for s in SPLITS})


def inspect(archive, split, index):
    name = f"{split}_{index}"
    data = archive.read(f"images/{name}.jpg")
    label = archive.read(f"labels/{name}.txt").decode("utf-8-sig")
    boxes, changes = clean(label)
    img = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2])<10 or (data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9")):
        raise ValueError(f"Damaged image: {name}")
    thumb = cv2.resize(img,(64,64),interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY),(9,8),interpolation=cv2.INTER_AREA)
    dhash = np.packbits(tiny[:,1:]>tiny[:,:-1]).tobytes().hex()
    category = "_".join(NAMES[i] for i in sorted({b[0] for b in boxes})) or "clear"
    row = dict(path=f"{split}/{name}.jpg",source=f"{split}.zip/images/{name}.jpg",
               sha256=sha256(data).hexdigest(),group=sha256(img).hexdigest(),dhash=dhash,
               shape=list(img.shape[:2]),category=category,boxes=boxes,changes=changes)
    return row,thumb


def scan():
    cv2.setNumThreads(1)
    rows,thumbs = [],[]
    for split,count in SPLITS.items():
        with ZipFile(DATA/f"{split}.zip") as z, ThreadPoolExecutor(4) as pool:
            names = [f.filename for f in z.infolist() if not f.is_dir()]
            indices = sorted(int(Path(n).stem.split("_")[-1]) for n in names if n.endswith(".jpg"))
            expected = {f"{p}/{split}_{i}.{ext}" for i in indices
                        for p,ext in (("images","jpg"),("labels","txt"))}
            if len(indices)!=count or set(names)!=expected or len(names)!=len(expected):
                raise ValueError(f"Unexpected image/label pairs in {split}.zip")
            for row,thumb in pool.map(lambda i:inspect(z,split,i),indices):
                rows.append(row)
                thumbs.append(thumb)
        print("audited",split,count,flush=True)
    return rows,thumbs


def pairs(rows,thumbs):
    buckets = defaultdict(list)
    values = [int(r["dhash"],16) for r in rows]
    for i,h in enumerate(values):
        candidates = set()
        for shift in range(0,64,16):
            bucket = buckets[shift,(h>>shift)&65535]
            candidates.update(bucket)
            bucket.append(i)
        for j in sorted(candidates):
            distance = (h^values[j]).bit_count()
            if distance<=3:
                diff = cv2.absdiff(thumbs[i],thumbs[j])
                yield i,j,distance,float(diff.mean()),int(np.count_nonzero(diff>20))


def stats(rows):
    boxes = Counter()
    for row in rows:
        for c,x,y,w,h in row["boxes"]:
            size = "small" if w*h<.01 else "medium" if w*h<.09 else "large"
            boxes[f"{NAMES[c]}_{size}"] += 1
    return dict(images=len(rows),scenes=Counter(r["category"] for r in rows),boxes=boxes,
                repairs=sum((Counter(r["changes"]) for r in rows),Counter()))



def audit(rows,thumbs):
    # Ordered by priority. The earliest member of each component owns the split.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unite(i,j):
        a,b = root(i),root(j)
        parent[max(a,b)] = min(a,b)

    splits = [r["path"].split("/")[0] for r in rows]
    report = dict(raw={},usable={},duplicates={},near_edges=Counter(),excluded=Counter())
    for key in ("sha256","group"):
        seen = {}
        duplicate = Counter()
        for i,r in enumerate(rows):
            j = seen.setdefault(r[key],i)
            if i!=j:
                duplicate[splits[i]+"->"+splits[j]] += 1
                unite(i,j)
        report["duplicates"][key] = duplicate

    for i,j,d,mae,changed in pairs(rows,thumbs):
        if mae<=3 and changed<=122:
            unite(i,j)
            report["near_edges"][splits[i]+"->"+splits[j]] += 1
    kept,excluded = [],["source,component_representative,reason"]
    for i,r in enumerate(rows):
        s = splits[i]
        rep = root(i)
        if splits[rep]!=s:
            reason = s+"->"+splits[rep]
            report["excluded"][reason] += 1
            excluded.append(f"{r['source']},{rows[rep]['source']},cross_split_component")
            continue
        path = f"{s}/{r['category']}/{Path(r['path']).name}"
        kept.append(dict(r,group=rows[rep]["source"],path=path))
    for s in SPLITS:
        report["raw"][s] = stats([r for i,r in enumerate(rows) if splits[i]==s])
        report["usable"][s] = stats([r for r in kept if r["path"].startswith(s+"/")])
    return kept,report,excluded


def materialize(folder,rows,report,excluded):
    manifest = "".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in rows)
    (folder/"manifest.jsonl").write_bytes(manifest.encode())
    (folder/"excluded.csv").write_bytes(("\n".join(excluded)+"\n").encode())
    (folder/"detect.yaml").write_bytes(yaml.safe_dump(CONFIG).encode())
    save(folder/"audit.json",report)
    for s in SPLITS:
        with ZipFile(DATA/f"{s}.zip") as z:
            for r in rows:
                rel = Path(r["path"])
                if rel.parts[0]!=s:
                    continue
                image = folder/"images"/rel
                label = (folder/"labels"/rel).with_suffix(".txt")
                image.parent.mkdir(parents=True,exist_ok=True)
                label.parent.mkdir(parents=True,exist_ok=True)
                image.write_bytes(z.read("images/"+rel.name))
                label.write_bytes("".join(" ".join(map(str,b))+"\n" for b in r["boxes"]).encode())
        print("prepared",s,report["usable"][s],flush=True)
