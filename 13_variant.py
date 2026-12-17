"""Run one P3 experiment with the Home-fire settings, or compare validation results."""
import argparse
import csv
from functools import partial
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from firewatch.common import ROOT, config, digest, save
from firewatch.protocol import DATASET, check_inputs

RUNS = ROOT/"03_experiments"
BASE = RUNS/"home640"
SOURCES = ("02_train.py", "firewatch/p3.py", "13_variant.py")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def variant(mode):
    return dict(mode=mode, architecture="YOLO11n-P3",
                implementation={f:digest(ROOT/f) for f in SOURCES[:2]})


def read_protocol(run, expected):
    p = load(run/"protocol.json")
    if p.get("variant")!=expected or p["task"]!="detect" or p["mode"]!="home":
        raise ValueError(f"Unexpected architecture in {run}")
    if (p["manifest"]!=digest(DATASET/"manifest.jsonl") or
            p["initial_weights"]!=digest(ROOT/"models/yolo11n.pt")):
        raise ValueError(f"Different data or initialization in {run}")
    for k,v in dict(config("home"),batch=4,workers=2).items():
        if k!="device" and p["params"][k]!=v:
            raise ValueError(f"{run}: different setting {k}={p['params'][k]}")
    batch = run/"batch.csv"
    if batch.exists():
        with batch.open() as f:
            if any(int(r["batch"])!=4 for r in csv.DictReader(f) if r.get("batch")):
                raise ValueError(f"Batch changed during training: {batch}")
    return p


def preflight(mode,device):
    from firewatch.p3 import attach
    if "trainer" not in inspect.signature(import_module("02_train").train).parameters:
        raise RuntimeError("Upload the variant-compatible 02_train.py")
    import_module("12_freeze").preflight(device)
    import torch
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel
    if BASE.exists():
        base = read_protocol(BASE,None)
        if (base["torch"],base["ultralytics"])!=(torch.__version__,ultralytics.__version__):
            raise ValueError("Use the same PyTorch / Ultralytics versions as home640")
    else:
        print("No local home640 reference. Cross-run checks deferred.")
    weights = ultralytics.YOLO(str(ROOT/"models/yolo11n.pt")).model
    net = DetectionModel(weights.yaml.copy(),nc=2,verbose=False)
    net.load(weights,verbose=False)
    net.eval()
    x = torch.randn(1,3,640,640)
    with torch.no_grad():
        before = net(x)[0]
        attach(net,mode).eval()
        after = net(x)[0]
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    print("P3",mode,"zero-init parity OK",list(after.shape),
          "parameters",sum(p.numel() for p in net.parameters()),flush=True)


def fit(a,run):
    from firewatch.p3 import VariantTrainer
    options = argparse.Namespace(mode="home",task="detect",config="home",weights=None,
        scratch=False,epochs=None,device=a.device,workers=2,batch=None if a.resume else 4,
        resume=a.resume)
    import_module("02_train").train(options,run,
        trainer=partial(VariantTrainer,variant_mode=a.variant),variant=variant(a.variant))


def execute(*args,log=None):
    cmd = [sys.executable,"-X","utf8","-u",*args]
    if log is None:
        code = subprocess.call(cmd,cwd=ROOT)
    else:
        with log.open("xb") as f, subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,
                                                     stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            code = proc.wait()
    if code:
        raise SystemExit(code)


def history(run):
    file = run/"run/results.csv"
    if not file.exists():
        return {}
    key = "metrics/mAP50-95(B)"
    with file.open() as f:
        return {int(r["epoch"]):float(r[key]) for r in csv.DictReader(f,skipinitialspace=True)
                if r.get(key) and r.get("lr/pg2")}


def metrics(report):
    meta,points = report["metadata"],report["points"]
    values = {k:meta[k] for k in ("map50","map50_95")}
    for label in ("fire","smoke"):
        values[label+"_ap50"] = meta["ap"].get(label,{}).get("ap50")
    for k in ("threshold","precision","recall","f1","fire_small_recall","smoke_small_recall",
              "background_fpr","no_fire_fpr","no_smoke_fpr","fp","fn"):
        values[k] = points["best_f1"][k]
    for budget in (1,2,5,10):
        key = f"fpr_{budget}"
        for k in ("recall","fire_small_recall","smoke_small_recall","background_fp_images"):
            values[key+"_"+k] = points[key][k]
    return values


def compare(run,mode):
    check_inputs()
    base = read_protocol(BASE,None)
    alt = read_protocol(run,variant(mode))
    if any(base[k]!=alt[k] for k in ("torch","ultralytics")):
        raise ValueError("Different training environments")
    runs = [BASE,run]
    histories = [history(r) for r in runs]
    for r,h in zip(runs,histories):
        print(r.name,"epochs",len(h),"best training-val mAP50-95",max(h.values(),default=None))
    common = histories[0].keys() & histories[1].keys()
    if common:
        epoch = max(common)
        print("Same epoch",epoch,"training-val mAP50-95",*[h[epoch] for h in histories])
    paths = [r/"validation/analysis/report.json" for r in runs]
    if not all(p.exists() for p in paths):
        print("Interim only. Wait for both validation reports.")
        return
    reports = [load(p) for p in paths]
    m,n = [r["metadata"] for r in reports]
    if any(m[k]!=n[k] for k in ("manifest","n","split","size","floor","nms","max_det")):
        raise ValueError("Different validation protocols")
    if m["split"]!="val" or m["n"]!=1093 or m["size"]!=640 or m["manifest"]!=base["manifest"]:
        raise ValueError("Expected full frozen Home-fire validation")
    rows = [metrics(report) for report in reports]
    for r,report in zip(runs,reports):
        if report["metadata"]["model"]!=digest(r/"run/weights/best.pt"):
            raise ValueError(f"Validation weight mismatch: {r}")
    if all((r/"frozen_home/seal.json").exists() for r in runs):
        for row,r,report in zip(rows,runs,reports):
            b = load(r/"export/benchmark.json")
            if b["model"]!=report["metadata"]["model"] or b["matching_images"]!=b["samples"]:
                raise ValueError("Export changed or inconsistent")
            row.update(params=b["params"],gflops=b["gflops"])
            for backend in (".pt",".onnx"):
                for k in ("mean_ms","p50_ms","p95_ms"):
                    row[backend+"_"+k] = b[backend][k]
    else:
        print("Export/seal pending or failed. Showing validation only.")
    print(f"{'metric':34} {'home640':>12} {mode:>12} {'delta':>12}")
    for k,x in rows[0].items():
        y = rows[1][k]
        if x is None or y is None:
            print(k,x,y,"N/A")
        else:
            print(f"{k:34} {x:12.5f} {y:12.5f} {y-x:+12.5f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=["A","B","AB"])
    p.add_argument("--device",choices=["0","cpu"],default="0")
    p.add_argument("--name")
    g = p.add_mutually_exclusive_group()
    for key in ("check","compare","post"):
        g.add_argument("--"+key,action="store_true")
    g.add_argument("--resume",type=Path)
    p.add_argument("--fit",action="store_true",help=argparse.SUPPRESS)
    a = p.parse_args()
    name = a.name or "home640_"+a.variant
    if Path(name).name!=name or name in (".","..",BASE.name):
        p.error("Use a separate experiment name")
    run = RUNS/name
    if a.compare:
        return compare(run,a.variant)
    if a.fit:
        if not (run/"train.log").exists() or (run/"protocol.json").exists():
            p.error("Expected a fresh experiment")
        return fit(a,run)
    if a.check:
        return preflight(a.variant,a.device)
    if not a.post:
        if run.exists():
            p.error("Existing directory. Use a new --name or --post.")
        if a.resume:
            read_protocol(a.resume.resolve().parents[2],variant(a.variant))
        execute(__file__,a.variant,"--device",a.device,"--check")
        run.mkdir(parents=True)
        for f in SOURCES:
            dest = run/"source"/f
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/f,dest)
        save(run/"source/run.json",dict(variant=variant(a.variant),visible=os.getenv("CUDA_VISIBLE_DEVICES")))
        execute(__file__,*sys.argv[1:],"--fit",log=run/"train.log")
    read_protocol(run,variant(a.variant))
    execute("07_baseline.py","--post","--name",name,"--device",a.device)
    if (BASE/"protocol.json").exists():
        compare(run,a.variant)


if __name__=="__main__":
    main()
