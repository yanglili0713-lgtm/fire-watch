"""Run and cache a Home-fire validation pass. Never tunes on test."""
import argparse
from collections import Counter
import json
from pathlib import Path

from firewatch.common import digest, save
from firewatch.integrity import verify
from firewatch.inference import TorchModel, SETTINGS
from firewatch.protocol import DATASET, check_inputs
import cv2
from ultralytics import YOLO


def collect(run, out, split="val", device="cpu", classifier=None):
    check_inputs()
    spec = json.loads((run/"protocol.json").read_text(encoding="utf8"))
    pt = run/"run/weights/best.pt"
    if spec["task"]!="detect" or spec["params"]["imgsz"]!=640:
        raise ValueError("Expected a detection experiment at 640")
    manifest = DATASET/"manifest.jsonl"
    rows = [json.loads(l) for l in manifest.read_text().splitlines()]
    if spec["mode"]!="home" or spec["manifest"]!=digest(manifest):
        raise ValueError("Expected frozen Home-fire split")
    from firewatch.protocol import hardware
    device = hardware(device)["device"]
    torch_device = "cuda:0" if device=="0" else device
    verify(DATASET,(split,))
    out.mkdir(parents=True)
    y = YOLO(str(pt))
    if y.names!={0:"fire",1:"smoke"}:
        raise ValueError(y.names)
    meta = dict(split=split,model=digest(pt),source=run.name,manifest=digest(manifest),device=device,
                task="detect",size=640,nms=SETTINGS["iou"],max_det=SETTINGS["max_det"],floor=.01)
    res = y.val(data=str(DATASET/"detect.yaml"),split=split,imgsz=640,batch=4,rect=False,workers=0,device=device,
                iou=.7,conf=.001,plots=split=="val",project=str(out),name="standard",verbose=False)
    meta["ap"] = {y.names[int(c)]:dict(ap50=float(res.box.ap50[i]),ap50_95=float(res.box.ap[i]))
                  for i,c in enumerate(res.box.ap_class_index)}
    meta["map50"] = float(res.box.map50)
    meta["map50_95"] = float(res.box.map)
    detector = TorchModel(pt,"detect",torch_device,640)
    if classifier:
        if split!="val":
            raise ValueError("classification diagnostics only on val")
        cls = TorchModel(classifier,"classify",torch_device,640)
        meta["classifier"] = digest(classifier)
        meta["class_counts_train"] = dict(Counter(r["category"] for r in rows if r["path"].startswith("train/")))
    sample = [r for r in rows if r["path"].startswith(split+"/")]
    with (out/"predictions.jsonl").open("x",encoding="utf8") as f:
        for i,r in enumerate(sample,1):
            img = cv2.imread(str(DATASET/"images"/r["path"]))
            h,w = img.shape[:2]
            targets = [dict(label=y.names[c],area=bw*bh,box=[(x-bw/2)*w,(z-bh/2)*h,(x+bw/2)*w,(z+bh/2)*h])
                       for c,x,z,bw,bh in r["boxes"]]
            preds = detector.detect(img,dict.fromkeys(("fire","smoke"),meta["floor"]))
            item = dict(source=r["source"],path=r["path"],shape=[h,w],category=r["category"],gt=targets,pred=preds)
            if classifier:
                item["cls"] = cls.classify(img)
            f.write(json.dumps(item)+"\n")
            if i%100==0:
                print(i,len(sample),flush=True)
    meta.update(n=len(sample),predictions=digest(out/"predictions.jsonl"))
    save(out/"metadata.json",meta)
    print(meta)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--classifier",type=Path)
    a = p.parse_args()
    collect(a.run.resolve(),a.output.resolve(),device=a.device,classifier=a.classifier)
