"""Validate Home-fire preconditions, seal a finished run, or score sealed thresholds once."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import shutil
from statistics import mean

from firewatch.common import ROOT, config, digest, save
from firewatch.diagnostics import match, measure
from firewatch.integrity import verify
from firewatch.protocol import DATASET, LOCK, check_inputs


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(condition,message):
    if not condition:
        raise ValueError(message)


def preflight(device):
    import onnx
    import ultralytics
    from firewatch.protocol import hardware
    check(ultralytics.__version__=="8.4.69","Install requirements-gpu.txt before training")
    hardware(device)
    import torch
    import onnxruntime as ort
    from ultralytics import YOLO
    check_inputs()
    print("torch",torch.__version__,"cuda",torch.cuda.is_available(),ort.get_available_providers())
    print("verified train+val",verify(DATASET))
    model = YOLO(str(ROOT/"models/yolo11n.pt"))
    check(model.task=="detect" and len(model.names)==80,"expected general pretrained YOLO11n")
    print(config("home"))


def trend(run):
    with (run/"run/results.csv").open() as f:
        rows = list(csv.DictReader(f,skipinitialspace=True))
    scores = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    peak = max(range(len(scores)),key=scores.__getitem__)+1
    delta = mean(scores[-5:])-mean(scores[-10:-5]) if len(scores)>=10 else None
    return dict(epochs=len(rows),peak=peak,map50_95=max(scores),delta_last5_previous5=delta)


def freeze(run):
    import onnx
    import torch
    check_inputs()
    spec = load(run/"protocol.json")
    params = spec["params"]
    check(spec["task"]=="detect" and spec["mode"]=="home","not a Home-fire training run")
    check(spec["manifest"]==digest(DATASET/"manifest.jsonl"),"manifest mismatch")
    check(params["epochs"] ==100,"unsupported training budget")
    for k,v in config("home").items():
        if k not in ("epochs","device","workers","batch"):
            check(params.get(k)==v,"changed baseline parameter "+k)
    check(spec.get("initial_weights",spec["sha256"])==digest(ROOT/"models/yolo11n.pt"),"initial weights mismatch")
    stats = trend(run)
    check(stats["epochs"]==params["epochs"] or stats["epochs"]>=params["patience"],"incomplete history")
    best = run/"run/weights/best.pt"
    last = run/"run/weights/last.pt"
    check(torch.load(last,map_location="cpu",weights_only=False)["epoch"]==-1,"unfinished run")
    meta = load(run/"validation/metadata.json")
    report = load(run/"validation/analysis/report.json")
    bench = load(run/"export/benchmark.json")
    check(meta==report["metadata"] and meta["split"]=="val" and meta["manifest"]==spec["manifest"],"validation mismatch")
    check(meta["size"]==640 and meta["model"]==digest(best)==bench["model"],"wrong weights")
    check(bench["manifest"]==spec["manifest"] and
          bench["calibrated_cut"]==report["points"]["best_f1"]["threshold"],"use --validation with export")
    check(report["points"]["best_f1"]["tp"]>0 and bench[".pt"]["rows"]>0,
          "No accepted detections for deployment parity. Review validation and benchmark.")
    check(bench["matching_images"]==bench["samples"] and bench["samples"]>=32 and
          bench["max_raw_abs_error"]<=.02 and bench["size"]==640,"parity incomplete")
    check(bench["onnx_sha256"]==digest(run/"export/model.onnx"),"ONNX changed")
    onnx.checker.check_model(str(run/"export/model.onnx"))
    dest = run/"frozen_home"
    dest.mkdir()
    files = [LOCK,run/"environment.json",run/"batch.csv",DATASET/"audit.json",DATASET/"manifest.jsonl",DATASET/"detect.yaml",run/"protocol.json",run/"train.yaml",
             run/"run/args.yaml",run/"run/results.csv",run/"run/epoch_seconds.csv",best,last,
             run/"export/model.onnx",run/"export/benchmark.json",run/"validation/analysis/report.json",
             ROOT/"02_configs/inference.yaml"]
    for file in files:
        shutil.copy2(file,dest/file.name)
    save(dest/"trend.json",stats)
    save(dest/"deployment.json",dict(model=bench["onnx_sha256"],pt=bench["model"],size=640,
         threshold=bench["calibrated_cut"],iou=meta["nms"],max_det=meta["max_det"]))
    save(dest/"seal.json",{p.name:digest(p) for p in dest.iterdir()})
    print(dest,stats)


def final_test(run,device):
    check_inputs()
    dest = run/"frozen_home"
    seal = load(dest/"seal.json")
    for name,expected in seal.items():
        check(digest(dest/name)==expected,name+" changed")
    check(digest(run/"run/weights/best.pt")==seal["best.pt"] and
          digest(run/"protocol.json")==seal["protocol.json"] and digest(LOCK)==seal[LOCK.name],"run changed")
    out = run/"final_test"
    import_module("10_validate").collect(run,out,"test",device)
    rows = [json.loads(l) for l in (out/"predictions.jsonl").read_text().splitlines()]
    for r in rows:
        r["pairs"] = match(r)
    thresholds = load(dest/"report.json")["points"]
    save(out/"report.json",dict(metadata=load(out/"metadata.json"),
        points={k:measure(rows,v["threshold"]) for k,v in thresholds.items()}))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["check","trend","seal","test"])
    p.add_argument("run",type=Path,nargs="?")
    p.add_argument("--device",default="cpu")
    a = p.parse_args()
    if a.action=="check":
        preflight(a.device)
    elif not a.run:
        p.error("run required")
    elif a.action=="trend":
        print(trend(a.run))
    elif a.action=="seal":
        freeze(a.run)
    else:
        final_test(a.run.resolve(),a.device)
