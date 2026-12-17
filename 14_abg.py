"""Single isolated AB-G run. GPU sharing requires an explicit opt-in."""
import argparse
import csv
from datetime import datetime
from importlib import import_module
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from firewatch.common import ROOT,config,digest,save
from firewatch.protocol import check_inputs,DATASET

driver = import_module("13_variant")
RUNS = driver.RUNS
BASE,AB = driver.BASE,RUNS/"home640_AB"
FILES = ("02_train.py","firewatch/p3.py","firewatch/abg.py","02_configs/abg.yaml")
SNAPSHOT = FILES+("14_abg.py","firewatch/abg_analysis.py","13_variant.py","tests/check_abg.py",
                  "10_validate.py","11_analyze.py","04_export.py","12_freeze.py","02_configs/inference.yaml")


def variant():
    return dict(mode="AB-G",architecture="YOLO11n-AB-G",
                implementation={p:digest(ROOT/p) for p in FILES})


def smi(*args):
    try:
        return subprocess.check_output(["nvidia-smi",*args],text=True,timeout=12).strip()
    except (OSError,subprocess.SubprocessError) as exc:
        raise SystemExit(f"Cannot confirm GPU status. No launch: {exc}") from exc


def snapshot(index,allow_shared=False):
    if allow_shared and index in (0,3):
        raise SystemExit("GPU 0 and 3 are reserved for Baseline and AB. No launch.")
    lines = smi("--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits")
    gpu = next((r for r in csv.reader(lines.splitlines(),skipinitialspace=True)
                if r and r[0]==str(index)),None)
    if not gpu or len(gpu)!=5 or not gpu[1].startswith("GPU-"):
        raise SystemExit("Physical GPU not found")
    _,uuid,used,free,util = gpu
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES")
    if assigned is not None and str(index) not in assigned.split(",") and uuid not in assigned.split(","):
        raise SystemExit("Outside CUDA_VISIBLE_DEVICES. Use an allocated GPU.")
    processes = smi("--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits")
    pids = []
    for proc in csv.reader(processes.splitlines(),skipinitialspace=True):
        if len(proc)!=2 or not proc[0].startswith("GPU-") or not proc[1].isdecimal():
            raise SystemExit("GPU process list ambiguous. No launch.")
        if proc[0]==uuid:
            pids.append(int(proc[1]))
    if not all(s.isdecimal() for s in (used,free,util)):
        raise SystemExit("Unknown GPU status. No launch.")
    if allow_shared:
        if int(free)<6144:
            raise SystemExit(f"GPU {index}: {free} MiB free, shared mode requires 6144 MiB. No launch.")
    elif pids or int(used)>256 or int(free)<6000 or int(util)>5:
        raise SystemExit(f"GPU {index} not idle: {used} MiB used, {util}% busy. No launch.")
    return dict(index=index,uuid=uuid,used_mib=int(used),free_mib=int(free),gpu_pct=int(util),
                allow_shared=allow_shared,existing_pids=pids)


def check_gpu(index,allow_shared=False):
    print(smi(),flush=True)
    readings = []
    for i in range(3):
        if i:
            time.sleep(3)
        readings.append(snapshot(index,allow_shared))
    if len({r["uuid"] for r in readings})!=1:
        raise SystemExit("GPU mapping changed")
    return readings


def verify_runs(candidate=None):
    check_inputs()
    if "trainer" not in inspect.signature(import_module("02_train").train).parameters:
        raise ValueError("Missing variant trainer support in 02_train.py")
    expected = dict(config("home"),batch=4,workers=2)
    if config("abg")!=expected:
        raise ValueError("AB-G configuration drift")
    runs = [(BASE,None),(AB,driver.variant("AB"))]
    if candidate:
        runs.append((candidate,variant()))
    args,lr,versions = [],[],[]
    for folder,kind in runs:
        spec = driver.read_protocol(folder,kind)
        actual = yaml.safe_load((folder/"run/args.yaml").read_text(encoding="utf8"))
        for k,v in dict(expected,cos_lr=False,split="val",pretrained=True).items():
            if k!="device" and actual.get(k)!=v:
                raise ValueError(f"{folder.name}: {k} differs: {actual.get(k)}")
        if not spec.get("resume") and spec["sha256"]!=spec["initial_weights"]:
            raise ValueError("Not initialized from locked COCO weights")
        args.append({k:v for k,v in actual.items() if k not in
                     ("device","data","save_dir","project","name","resume","model","exist_ok")})
        env = driver.load(folder/"environment.json")
        versions.append((spec["torch"],spec["ultralytics"],env["torchvision"],env["cuda_build"]))
        with (folder/"run/results.csv").open() as f:
            lr.append({int(r["epoch"]):tuple(float(r[k]) for k in ("lr/pg0","lr/pg1","lr/pg2"))
                       for r in csv.DictReader(f,skipinitialspace=True) if r.get("lr/pg2")})
        if not (folder/"batch.csv").is_file():
            raise ValueError("Missing actual batch log")
        print(folder.name,"completed epochs",len(lr[-1]),flush=True)
    for item in args[1:]:
        diff = [k for k in args[0].keys()|item.keys() if args[0].get(k)!=item.get(k)]
        if diff:
            raise ValueError(f"Resolved arguments differ: {diff}")
    common = set.intersection(*(set(history) for history in lr))
    if not common or any(len({history[e] for history in lr})!=1 for e in common):
        raise ValueError("No comparable epochs or learning rates differ")
    if len(set(versions))!=1:
        raise ValueError("Reference training versions differ")
    print("Shared epochs with matching LR:",len(common))
    return versions[0]


def fit(run,index,resume,allow_shared=False):
    # Child process. Check again immediately before initializing the CUDA runtime.
    device = snapshot(index,allow_shared)
    if device["uuid"]!=os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError("Device mismatch")
    import torch
    import ultralytics
    import torchvision
    from firewatch.abg import ABGTrainer
    versions = verify_runs()
    if versions!=(torch.__version__,ultralytics.__version__,torchvision.__version__,torch.version.cuda):
        raise RuntimeError("Activate the original paper_gpu environment")
    device = snapshot(index,allow_shared)
    if device["uuid"]!=os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError("Device mapping changed")
    if torch.cuda.device_count()!=1 or not torch.cuda.is_available():
        raise RuntimeError("Expected one visible CUDA device")
    torch.cuda.init()
    print("Selected",device,torch.cuda.get_device_name(0),flush=True)
    opts = argparse.Namespace(mode="home",task="detect",config="abg",weights=None,
        scratch=False,epochs=None,device="0",workers=2,batch=None if resume else 4,resume=resume)
    if resume:
        (run/"run").mkdir()
        shutil.copyfile(resume.parents[1]/"gate_history.csv",run/"run/gate_history.csv")
    import_module("02_train").train(opts,run,trainer=ABGTrainer,variant=variant())


def compare(run):
    from firewatch.abg_analysis import compare
    verify_runs(run)
    runs = [BASE,AB,run]
    for r in runs:
        if not (r/"frozen_home/seal.json").exists():
            print("Comparison deferred until sealed:",r)
            return
    out = run/"comparisons"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    compare(runs,out,remeasure=True)


def post(run,device):
    verify_runs(run)
    val = run/"validation"
    report = val/"analysis/report.json"
    if not (val/"metadata.json").exists():
        driver.execute("10_validate.py",run,val,"--device",device)
    if not report.exists():
        driver.execute("11_analyze.py",val)
    if not (run/"gate_analysis/summary.json").exists():
        driver.execute("-c","from firewatch.abg_analysis import diagnose; import sys; "
                       "from pathlib import Path; diagnose(Path(sys.argv[1]),sys.argv[2])",run,device)
    if not (run/"export/benchmark.json").exists():
        driver.execute("04_export.py",run,"--validation",report,"--samples","100","--warmup","10")
    if not (run/"frozen_home/seal.json").exists():
        driver.execute("12_freeze.py","seal",run)
    compare(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check",action="store_true",help="CPU-only integration checks")
    actions.add_argument("--inventory",action="store_true")
    actions.add_argument("--gpu",type=int,help="explicitly allocated physical GPU index")
    parser.add_argument("--allow-shared",action="store_true",
                        help="allow an authorized shared GPU with >=6144 MiB free, excluding GPUs 0 and 3")
    actions.add_argument("--compare",action="store_true")
    actions.add_argument("--post",action="store_true",help="finish postprocessing on CPU")
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--name",default="home640_ABG")
    a = parser.parse_args()
    if not a.name.startswith("home640_ABG") or Path(a.name).name!=a.name:
        parser.error("Use an isolated home640_ABG... name")
    run = RUNS/a.name
    if (a.resume or a.allow_shared) and a.gpu is None:
        parser.error("--resume and --allow-shared require --gpu N")
    if a.inventory:
        print(smi())
        return
    if a.check:
        if BASE.exists() or AB.exists():
            verify_runs()
        driver.execute("tests/check_abg.py","--full")
        return
    if a.compare:
        return compare(run)
    if a.post:
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        return post(run,"cpu")
    if run.exists():
        parser.error("Existing experiment, use --post or a new name")
    if a.allow_shared:
        print("Shared GPU mode: existing jobs may slow down. Free memory is not reserved.",flush=True)
    readings = check_gpu(a.gpu,a.allow_shared)
    verify_runs()
    if a.resume:
        a.resume = a.resume.resolve()
        if a.resume.name!="last.pt" or a.resume.parents[2].parent!=RUNS:
            parser.error("Use an AB-G last.pt from 03_experiments")
        driver.read_protocol(a.resume.parents[2],variant())
    # Run smoke checks in a CPU-only subprocess, never on another user's GPU.
    driver.execute("tests/check_abg.py","--full")
    readings += check_gpu(a.gpu,a.allow_shared)
    gpu = readings[-1]
    if readings[0]["uuid"]!=gpu["uuid"]:
        raise SystemExit("GPU mapping changed")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=gpu["uuid"])
    run.mkdir()
    for p in SNAPSHOT:
        dest = run/"source"/p
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/p,dest)
    save(run/"source/experiment.json",dict(variant=variant(),gpu_checks=readings,allow_shared=a.allow_shared,
        files={p:digest(ROOT/p) for p in SNAPSHOT},reference=[BASE.name,AB.name]))
    driver.execute("-c","from importlib import import_module; from pathlib import Path; import sys; "
                   "import_module('14_abg').fit(Path(sys.argv[1]),int(sys.argv[2]),"
                   "Path(sys.argv[3]) if sys.argv[3] else None,allow_shared=sys.argv[4]=='1')",
                   run,str(a.gpu),str(a.resume or ""),str(int(a.allow_shared)),log=run/"train.log")
    # Recheck the same card under the selected policy after training exits.
    try:
        check_gpu(a.gpu,a.allow_shared)
    except (OSError,subprocess.SubprocessError,ValueError,SystemExit) as exc:
        print("GPU no longer eligible. CPU postprocessing:",exc)
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        return post(run,"cpu")
    post(run,"0")


if __name__=="__main__":
    main()
