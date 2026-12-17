import argparse
import json
from pathlib import Path
from firewatch.common import ROOT, save, digest
from ultralytics import YOLO


def evaluate(run,split,device):
    spec = json.loads((run/"protocol.json").read_text(encoding="utf8"))
    if split=="test":
        raise ValueError("Use 12_freeze.py test with sealed weights only")
    if spec["task"]=="detect":
        from importlib import import_module
        out = run/"validation"
        import_module("10_validate").collect(run,out,device=device)
        return import_module("11_analyze").analyze(out,out/"analysis")
    pt = run/"run/weights/best.pt"
    dataset = ROOT/"01_dataset"/spec["mode"]
    if digest(dataset/"manifest.jsonl")!=spec["manifest"]:
        raise ValueError("dataset changed")
    from firewatch.integrity import verify
    verify(dataset,(split,))
    size = spec["params"]["imgsz"]
    report = dict(sha256=digest(pt),split=split,manifest=spec["manifest"],device=device,imgsz=size)
    out = run/("eval_"+split)
    out.mkdir()
    y = YOLO(str(pt))
    res = y.val(data=str(dataset/"images"),split=split,
                imgsz=size,workers=0,batch=8,device=device,project=str(out),name="plots",plots=True)
    report["ultralytics"] = {k:float(v) for k,v in res.results_dict.items()}
    save(out/"report.json",report)
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--device",default="cpu")
    a = p.parse_args()
    evaluate(a.run.resolve(),a.split,a.device)
