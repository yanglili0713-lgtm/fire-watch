"""Export a private copy, compare outputs and time the same validation inputs."""
import argparse
import os
import platform
from pathlib import Path
import shutil
import time
import json

from firewatch.common import ROOT, save, digest, config
from firewatch.inference import OnnxModel, TorchModel

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0]
    return platform.processor() or platform.machine()


def compare(a,b,task):
    if len(a)!=len(b):
        return False
    remaining = list(b)
    for row in a:
        match = next((x for x in remaining if x["label"]==row["label"]
                      and abs(x["confidence"]-row["confidence"])<=.002
                      and (task=="classify" or np.allclose(x["box"],row["box"],atol=1))),None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def export(run,device,samples,warmup,dest,validation=None):
    spec = json.loads((run/"protocol.json").read_text(encoding="utf8"))
    task = spec["task"]
    size = spec["params"]["imgsz"]
    cut = None
    dataset = ROOT/"01_dataset"/spec["mode"]
    if spec["mode"]=="home" and task=="detect" and (size!=640 or validation is None):
        raise ValueError("Home-fire export requires 640 and --validation")
    if validation is not None:
        from firewatch.protocol import check_inputs, DATASET
        check_inputs()
        val = json.loads(validation.read_text(encoding="utf8"))
        if (task!="detect" or val["metadata"]["split"]!="val"
            or val["metadata"]["manifest"]!=digest(DATASET/"manifest.jsonl")
            or val["metadata"]["model"]!=digest(run/"run/weights/best.pt")):
            raise ValueError("validation report mismatch")
        cut = val["points"]["best_f1"]["threshold"]
        dataset = DATASET
    out = run/dest
    out.mkdir()
    pt = out/"model.pt"
    shutil.copy2(run/"run/weights/best.pt",pt)
    y = YOLO(str(pt))
    report = dict(task=task,model=digest(pt),size=size,batch=1,cpu=cpu_name(),device=device,
        gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        torch=torch.__version__,onnxruntime=ort.__version__,warmup=warmup,samples=samples,
        preprocessing=True,postprocessing=True,io=False,params=sum(x.numel() for x in y.model.parameters()),
        gflops=get_flops(y.model,imgsz=size))
    path = Path(y.export(format="onnx",opset=17,simplify=False,dynamic=False,nms=False,imgsz=size,device="cpu"))
    onnx.checker.check_model(str(path))
    report["onnx_sha256"] = digest(path)
    models = [TorchModel(pt,task,device,size),OnnxModel(path,task,device)]
    session = models[1].session
    report["nodes"] = [(x.name,x.type,x.shape) for x in session.get_inputs()+session.get_outputs()]
    data = dataset/"images/val"
    report.update(calibrated_cut=cut,manifest=digest(dataset/"manifest.jsonl"))
    files = [p for p in sorted(data.glob("*/*")) if p.suffix.lower() in {".jpg",".png",".jpeg"}]
    if not 1<=samples<=len(files) or warmup<0:
        raise ValueError("invalid benchmark sample or warmup count")
    chosen = [files[i] for i in np.linspace(0,len(files)-1,samples,dtype=int)]
    save(out/"sample_paths.json",[p.relative_to(dataset).as_posix() for p in chosen])
    images = [cv2.imread(str(p)) for p in chosen]
    predictions = []
    for model,weights in zip(models,[pt,path]):
        predict = getattr(model,task)
        if cut is not None:
            from functools import partial
            predict = partial(predict,thresholds=dict.fromkeys(("fire","smoke"),cut))
        for _ in range(warmup):
            predict(images[0])
        times, results = [], []
        for image in images:
            start = time.perf_counter()
            results.append(predict(image))
            times.append((time.perf_counter()-start)*1000)
        report[weights.suffix] = dict(bytes=weights.stat().st_size,mean_ms=np.mean(times),
            p50_ms=np.percentile(times,50),p95_ms=np.percentile(times,95),fps=1000/np.mean(times),
            rows=sum(map(len,results)))
        predictions.append(results)
    report["matching_images"] = sum(compare(a,b,task) for a,b in zip(*predictions))
    # Raw output comparison also covers images with no accepted boxes.
    errors = []
    for image in images:
        x = cv2.resize(image,(size,size))
        a,b = (model.predict(x) for model in models)
        errors.append(float(np.max(np.abs(a-b))))
    report["max_raw_abs_error"] = max(errors)
    save(out/"benchmark.json",report)
    print(report)
    if report["matching_images"]!=samples or max(errors)>(.02 if task=="detect" else .002):
        raise ValueError("Check parity report")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--samples",type=int,default=32)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--dest",default="export")
    p.add_argument("--validation",type=Path,help="Home-fire validation analysis/report.json")
    a = p.parse_args()
    export(a.run.resolve(),a.device,a.samples,a.warmup,a.dest,a.validation)
