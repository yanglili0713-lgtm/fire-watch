"""CPU-only checks. Small real-data fixture lives exclusively in 04_outputs."""
import argparse
from copy import deepcopy
import csv
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
from uuid import uuid4

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from firewatch.common import ROOT,OUT,config,digest,save
from firewatch.protocol import DATASET,check_inputs
from firewatch.abg import ABGTrainer,add_gate,GatedP3
from firewatch.p3 import attach
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops
from ultralytics.cfg import get_cfg


def samples():
    rows = [json.loads(s) for s in (DATASET/"manifest.jsonl").read_text().splitlines()]
    for split,n in (("train",4),("val",2)):
        for label in ("fire","clear","smoke","fire_smoke"):
            yield from [r for r in rows if r["path"].startswith(f"{split}/{label}/")][:n]


def quick():
    torch.set_num_threads(min(torch.get_num_threads(),4))
    check_inputs()
    assert config("abg")==dict(config("home"),workers=2,batch=4)
    torch.manual_seed(42)
    weights = YOLO(str(ROOT/"models/yolo11n.pt")).model
    base = DetectionModel(deepcopy(weights.yaml), nc=2, verbose=False)
    base.load(weights,verbose=False)
    sd = weights.state_dict()
    same = {k:v for k,v in sd.items() if v.shape==base.state_dict()[k].shape}
    assert len(same)==448 and all(k.startswith("model.23.cv3.") for k in sd.keys()-same.keys())
    assert all(torch.equal(base.state_dict()[k],v) for k,v in same.items())
    state = torch.get_rng_state()
    ab = attach(deepcopy(base),"AB").eval()
    net = add_gate(deepcopy(ab)).eval()
    assert torch.equal(state,torch.get_rng_state())
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in ab.state_dict().items())
    count = lambda m:sum(p.numel() for p in m.parameters())
    params,flops = [count(m) for m in (base,ab,net)],[get_flops(m,imgsz=640) for m in (base,ab,net)]
    assert params[2]-params[1]==129
    block = net.model[16]
    captured = {}
    def hook(key):
        def capture(module,inputs,output):
            captured[key] = output.detach()
        return capture
    hooks = [layer.register_forward_hook(hook(k)) for k,layer in
             (("p2",net.model[2]),("x",block.original),("d",block.detail),
              ("b",block.context),("logit",block.gate))]
    rows = [r for r in samples() if r["path"].startswith("train/")][::4]
    images = [cv2.resize(cv2.imread(str(DATASET/"images"/r["path"])),(640,640)) for r in rows]
    images = torch.stack([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1) for im in images]).float()/255
    labels = torch.tensor([[i,*b] for i,r in enumerate(rows) for b in r["boxes"]],dtype=torch.float)
    batch = dict(img=images, batch_idx=labels[:,0], cls=labels[:,1:2],bboxes=labels[:,2:])
    with torch.no_grad():
        actual = net(images)[0]
        assert actual.shape==(4,6,8400) and torch.equal(actual,ab(images)[0])
    for h in hooks:
        h.remove()
    # Separately verify unit gating on nonzero detail.
    assert torch.all(2*block.gate(torch.randn(1,128,80,80)).sigmoid()==1)
    shapes = {k:list(z.shape) for k,z in captured.items()}
    assert shapes["p2"]==[4,64,160,160] and shapes["logit"]==[4,1,80,80]
    assert all(shapes[k]==[4,64,80,80] for k in ("x","d","b"))
    assert torch.count_nonzero(captured["logit"])==0
    net.args = get_cfg(overrides=config("abg"))
    net.train()
    for p in net.model[-1].dfl.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
    tracked = {"A":block.detail.mix[-1].weight,"B":block.context.mix[-1].weight,
               "G":block.gate.weight,"bias":block.gate.bias}
    steps = []
    for step in range(3):
        old = {k:p.detach().clone() for k,p in tracked.items()}
        opt.zero_grad(set_to_none=True)
        loss,parts = net(batch)
        loss.sum().backward()
        grads = {k:float(p.grad.norm()) for k,p in tracked.items()}
        assert all(torch.isfinite(p.grad).all() for p in tracked.values())
        assert grads["A"]>0 and grads["B"]>0
        assert (grads["G"]==0)==(step==0)
        opt.step()
        delta = {k:float((old[k]-p.detach()).norm()) for k,p in tracked.items()}
        assert all(delta[k]>0 for k in ("A","B")) and (step==0 or delta["G"]>0)
        steps.append(dict(step=step+1,box_cls_dfl=parts.tolist(),grad=grads,update=delta))
    info = dict(transferred=len(same),identical=True,gate_init=1,rng_preserved=True,
                params=params,gflops=flops,shapes=shapes,steps=steps)
    print(json.dumps(info),flush=True)
    return info


def raw_errors(pt,ort):
    if pt.shape!=(1,6,8400) or ort.shape!=pt.shape:
        raise ValueError(f"Unexpected AB-G outputs: {pt.shape}, {ort.shape}")
    if not np.isfinite(pt).all() or not np.isfinite(ort).all():
        raise ValueError("Non-finite detection outputs")
    delta = np.abs(pt-ort)
    scores = [a[0,4:] for a in (pt,ort)]
    peaks = [s.max(axis=0) for s in scores]
    active = np.maximum(*peaks)>=.001
    return dict(box_max=float(delta[:,:4].max()),score_max=float(delta[:,4:].max()),
                cut_crossings=int(np.count_nonzero((peaks[0]>=.001)!=(peaks[1]>=.001))),
                class_flips=int(np.count_nonzero(active & (scores[0].argmax(0)!=scores[1].argmax(0)))))


def parity(second,small):
    """Check all anchors on actual padded inputs, before discontinuous NMS."""
    from firewatch.inference import OnnxModel,TorchModel
    from firewatch.abg_analysis import load
    compare = importlib.import_module("04_export").compare
    pt = TorchModel(second/"export/model.pt","detect","cpu",640)
    ort = OnnxModel(second/"export/model.onnx","detect","cpu")
    if pt.classes!=ort.classes or pt.classes!=["fire","smoke"]:
        raise ValueError("Detector label order changed")
    paths = load(second/"export/sample_paths.json")
    if len(set(paths))!=8 or any(not p.startswith("images/val/") or ".." in Path(p).parts for p in paths):
        raise ValueError("Expected eight fixture validation images")
    report = []
    for path in paths:
        image = cv2.imread(str(small/path))
        raw,low,standard = [],[],[]
        for model in (pt,ort):
            # Capture the exact letterboxed tensor output used by detect(). Replay
            # it at the normal evaluation floor without another forward pass.
            def capture(canvas):
                raw.append(predict(canvas))
                return raw[-1]
            predict = model.predict
            with patch.object(model,"predict",side_effect=capture):
                low.append(model.detect(image,dict(fire=.001,smoke=.001)))
            with patch.object(model,"predict",return_value=raw[-1]):
                standard.append(model.detect(image,dict(fire=.01,smoke=.01)))
        item = dict(path=path,**raw_errors(*raw),low_counts=list(map(len,low)),
                    low_match=compare(*low,"detect"),standard_counts=list(map(len,standard)),
                    standard_match=compare(*standard,"detect"))
        item["passed"] = item["box_max"]<=.02 and item["score_max"]<=1e-6 and item["standard_match"]
        if not item["passed"] or not item["low_match"]:
            print("FAIL" if not item["passed"] else "WARN: low-score NMS differs",item,flush=True)
        report.append(item)
    log = second/("parity_"+uuid4().hex[:8]+".json")
    save(log,report)
    print("Letterbox parity",log,"max box",max(r["box_max"] for r in report),
          "max score",max(r["score_max"] for r in report),
          "matches at .001",sum(r["low_match"] for r in report),"/",len(report),flush=True)
    if not all(r["passed"] for r in report):
        raise ValueError(f"AB-G raw output or validation-floor mismatch. Inspect {log}")


def fixture(work):
    runner = importlib.import_module("02_train")
    small = work/"01_dataset/home"
    small.mkdir(parents=True)
    (work/"02_configs").mkdir()
    shutil.copyfile(ROOT/"02_configs/abg.yaml",work/"02_configs/abg.yaml")
    shutil.copyfile(DATASET/"detect.yaml",small/"detect.yaml")
    with (small/"manifest.jsonl").open("x") as f:
        for r in samples():
            f.write(json.dumps(r)+"\n")
            for kind in ("images","labels"):
                rel = Path(kind)/r["path"]
                if kind=="labels":
                    rel = rel.with_suffix(".txt")
                (small/rel).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(DATASET/rel,small/rel)
    runner.ROOT = work
    opts = argparse.Namespace(config="abg",task="detect",mode="home",scratch=False,weights=ROOT/"models/yolo11n.pt",
                             resume=None,epochs=2,batch=4,device="cpu",workers=0)
    extra = dict(trainer=ABGTrainer,variant=dict(mode="AB-G",fixture=True))
    first,second = work/"first",work/"resumed"
    first.mkdir()
    (first/"PAUSE").touch()
    try:
        runner.train(opts,first,**extra)
    except SystemExit as ex:
        assert ex.code==75
    else:
        raise AssertionError("Pause ignored")
    opts.resume = first/"run/weights/last.pt"
    opts.weights = opts.epochs = opts.batch = None
    old = digest(opts.resume)
    second.mkdir()
    (second/"run").mkdir()
    shutil.copyfile(first/"run/gate_history.csv",second/"run/gate_history.csv")
    runner.train(opts,second,**extra)
    assert digest(opts.resume)==old
    for file in ("results.csv","epoch_seconds.csv","gate_history.csv"):
        with (second/"run"/file).open() as f:
            assert [int(r[0]) for r in list(csv.reader(f))[1:]]==[1,2]
    block = YOLO(str(second/"run/weights/best.pt")).model.model[16]
    assert isinstance(block,GatedP3) and block.gate.weight.abs().max()>0
    from firewatch import diagnostics, protocol
    validate = importlib.import_module("10_validate")
    analyze = importlib.import_module("11_analyze")
    export = importlib.import_module("04_export")
    validate.DATASET = analyze.DATASET = diagnostics.DATASET = protocol.DATASET = small
    export.ROOT = work
    val = second/"validation"
    validate.collect(second,val,device="cpu")
    analyze.analyze(val,val/"analysis")
    export.export(second,"cpu",8,1,"export",val/"analysis/report.json")
    from firewatch import abg_analysis as audit
    parity(second,small)
    audit.diagnose(second,"cpu",small)
    audit.compare([second],work/"fixture_reporting",small,remeasure=True)
    results = audit.load(second/"gate_analysis/summary.json")
    assert 0 < results["g"]["all_valid"]["mean"] < 2
    assert results["threshold"]==results["fixed_G1"]["threshold"]
    print("PASS AB-G resume, validation, error analysis and export")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full",action="store_true")
    group.add_argument("--recheck",help="Replay an existing CPU fixture by ID without training")
    args = parser.parse_args()
    if args.recheck:
        if len(args.recheck)!=32 or any(ch not in "0123456789abcdef" for ch in args.recheck):
            parser.error("Expected a 32-digit fixture ID")
        work = OUT/"abg_check"/args.recheck
        torch.set_num_threads(min(torch.get_num_threads(),4))
        parity(work/"resumed",work/"01_dataset/home")
        sys.exit(0)
    work = OUT/"abg_check"/uuid4().hex
    work.mkdir(parents=True)
    print("Fixture only",work,flush=True)
    save(work/"quick.json",quick())
    if args.full:
        fixture(work)
