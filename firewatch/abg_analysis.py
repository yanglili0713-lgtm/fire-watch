"""Validation-only gate diagnostics and paired class-specific operating points."""
from importlib import import_module
import json
from time import perf_counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .common import digest,save
from .diagnostics import match,measure,write_csv
from .protocol import DATASET


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def predictions(cache, data=DATASET):
    meta = load(cache/"metadata.json")
    file = cache/"predictions.jsonl"
    if (meta["split"]!="val" or meta["manifest"]!=digest(data/"manifest.jsonl")
            or meta["predictions"]!=digest(file)):
        raise ValueError("Only unmodified validation predictions are eligible")
    expected = [r["path"] for r in map(json.loads,(data/"manifest.jsonl").read_text().splitlines())
                if r["path"].startswith("val/")]
    rows = list(map(json.loads,file.read_text(encoding="utf8").splitlines()))
    if [r["path"] for r in rows]!=expected or len(rows)!=meta["n"]:
        raise ValueError("Incomplete validation")
    for r in rows:
        r["pairs"] = match(r)
    return rows


def class_budgets(rows):
    # Match high scores first. A lower single-class cut cannot reduce that class's TP.
    curve = [measure(rows,i/100) for i in range(1,101)]
    table = []
    for label in ("fire","smoke"):
        neg = "no_"+label
        for budget in (1,2,5,10):
            valid = next((r for r in curve if r[neg+"_images"] and
                          100*r[neg+"_fp_images"]<=budget*r[neg+"_images"]),None)
            table.append(dict(label=label,budget_pct=budget,negative_images=curve[0][neg+"_images"],
                threshold=valid["threshold"] if valid else None,
                false_alarm_images=valid[neg+"_fp_images"] if valid else None,
                actual_fpr=valid[neg+"_fpr"] if valid else None,
                recall=valid[label+"_recall"] if valid else None,
                small_recall=valid[label+"_small_recall"] if valid else None))
    return table


def region_maps(row):
    # Consistent with OnnxModel.detect. Rasterize at 640, then area-weight gate cells.
    h,w = row["shape"]
    scale = 640/max(h,w)
    nh,nw = max(1,round(h*scale)),max(1,round(w*scale))
    y,x = (640-nh)//2,(640-nw)//2
    region = np.full((640,640),-1,dtype=np.int8)
    valid = region[y:y+nh,x:x+nw]
    valid.fill(0)
    for box in row["gt"]:
        l,t,r,b = box["box"]
        valid[max(0,int(t*nh/h)):int(np.ceil(b*nh/h)),
              max(0,int(l*nw/w)):int(np.ceil(r*nw/w))] |= 1 if box["label"]=="fire" else 2
    maps = {name:cv2.resize((region==i).astype("float32"),(80,80),interpolation=cv2.INTER_AREA)
            for i,name in enumerate(("outside_gt","fire","smoke","overlap"))}
    maps["all_valid"] = sum(maps.values())
    return maps,(y,x,nh,nw)


class Distribution:
    def __init__(self):
        self.count = self.total = self.second = self.near = self.sat = 0.
        self.hist = np.zeros(40)

    def update(self,g,w):
        self.count += float(w.sum())
        self.total += float((g*w).sum())
        self.second += float((g*g*w).sum())
        self.near += float(w[np.abs(g-1)<=.05].sum())
        self.sat += float(w[np.abs(g-1)>=.95].sum())
        self.hist += np.histogram(g,bins=40,range=(0,2),weights=w)[0]

    def result(self):
        if not self.count:
            return None
        avg = self.total/self.count
        return dict(effective_cells=self.count,mean=avg,std=max(0,self.second/self.count-avg**2)**.5,
                    near_one=self.near/self.count,saturated=self.sat/self.count,
                    histogram_0_to_2_step_005=self.hist.tolist())


def overlay(folder,row,img,box,g,cut):
    y,x,nh,nw = box
    heat = cv2.resize(g,(640,640))[y:y+nh,x:x+nw]
    heat = cv2.resize(heat,(img.shape[1],img.shape[0]))
    # Fixed scale: blue suppresses, white is neutral, red boosts.
    color = np.stack((2-heat,1-np.abs(heat-1),heat),axis=-1)
    output = cv2.addWeighted(img,.50,(255*color.clip(0,1)).astype(np.uint8),.50,0)
    for item in row["gt"]+[p for p in row["pred"] if p["confidence"]>=cut]:
        l,t,r,b = map(round,item["box"])
        pred = "confidence" in item
        c = (0,165,255) if pred else (0,255,0)
        caption = (f"P {item['confidence']:.2f} " if pred else "GT ")+item["label"]
        cv2.rectangle(output,(l,t),(r,b),c,2)
        cv2.putText(output,caption,(l,max(15,t-5)),0,.5,c,1)
    folder.mkdir(exist_ok=True)
    path = folder/(Path(row["path"]).stem+".jpg")
    path.write_bytes(cv2.imencode(".jpg",np.hstack([img,output]))[1].tobytes())


def response(run,out,rows,cut,device,data):
    import torch
    from .inference import TorchModel
    from .abg import GatedP3
    model = TorchModel(run/"run/weights/best.pt","detect","cpu" if device=="cpu" else "cuda:0",640)
    fusion = model.net.model[16]
    if not isinstance(fusion,GatedP3):
        raise ValueError("Missing G")
    tensors = {}
    def hook(k):
        def record(module,args,value):
            tensors[k] = value.detach().float()
        return record
    handles = [getattr(fusion,k).register_forward_hook(hook(k)) for k in ("original","detail","context","gate")]
    dist,items,examples = {},[],dict(fire_miss=0,background_fp=0)
    energy = np.zeros(4)
    try:
        for r in rows:
            image = cv2.imread(str(data/"images"/r["path"]))
            model.detect(image,dict(fire=.01,smoke=.01))
            g = tensors["gate"].sigmoid()*2
            fields = [tensors["original"],tensors["detail"],tensors["context"],g*tensors["detail"]]
            maps,box = region_maps(r)
            mask = torch.as_tensor(maps["all_valid"],device=g.device)
            e = torch.stack([(v.square()*mask).sum() for v in fields]).cpu().double().numpy()
            if not np.isfinite(e).all() or e[0]<=0:
                raise ValueError("Invalid P3 feature energy")
            energy += e
            ratios = np.sqrt(e[1:]/e[0])
            gate = g.cpu().numpy()[0,0].astype(float)
            item = dict(path=r["path"],a_rms_ratio=ratios[0],b_rms_ratio=ratios[1],ga_rms_ratio=ratios[2])
            for label,w in maps.items():
                dist.setdefault(label,Distribution()).update(gate,w)
                item["g_"+label] = float(np.average(gate,weights=w)) if w.sum() else None
            hits = {i for j,i in r["pairs"] if i is not None and r["pred"][j]["confidence"]>=cut}
            item["fire_miss"] = any(b["label"]=="fire" and i not in hits for i,b in enumerate(r["gt"]))
            item["background_fp"] = not r["gt"] and any(p["confidence"]>=cut for p in r["pred"])
            for name in examples:
                if item[name]:
                    overlay(out/name,r,image,box,gate,cut)
                    examples[name] += 1
            items.append(item)
    finally:
        for h in handles:
            h.remove()
    write_csv(out/"per_image.csv",items)
    return dict(energy_ratios_rms=dict(zip(("A","B","G_times_A"),np.sqrt(energy[1:]/energy[0]).tolist())),
                g={k:v.result() for k,v in dist.items()},examples=examples)


def diagnose(run,device="cpu",data=DATASET):
    import torch
    from .abg import GatedP3
    cache = run/"validation"
    out = run/"gate_analysis"
    report = load(cache/"analysis/report.json")
    meta = report["metadata"]
    weights = run/"run/weights/best.pt"
    if meta!=load(cache/"metadata.json") or digest(weights)!=meta["model"]:
        raise ValueError("Stale validation")
    rows = predictions(cache,data)
    cut = report["points"]["best_f1"]["threshold"]
    if out.exists():
        if load(out/"summary.json")["model"]!=meta["model"]:
            raise ValueError("Gate analysis belongs to another checkpoint")
        return
    with TemporaryDirectory(dir=run) as tmp:
        tmp = Path(tmp)
        folder = tmp/"gate_analysis"
        folder.mkdir()
        results = response(run,folder,rows,cut,device,data)
        # Counterfactual on a temporary copy only. Preserve all upstream and BN weights.
        probe = tmp/"fixed_G1"
        (probe/"run/weights").mkdir(parents=True)
        shutil.copyfile(run/"protocol.json",probe/"protocol.json")
        ckpt = torch.load(weights,map_location="cpu",weights_only=False)
        for net in (ckpt.get("ema"),ckpt.get("model")):
            if net is not None:
                if not isinstance(net.model[16],GatedP3):
                    raise ValueError("Expected AB-G")
                with torch.no_grad():
                    net.model[16].gate.weight.zero_()
                    net.model[16].gate.bias.zero_()
        torch.save(ckpt,probe/"run/weights/best.pt")
        fixed = folder/"fixed_G1"
        import_module("10_validate").collect(probe,fixed,device=device)
        fixed_rows = predictions(fixed,data)
        fixed_meta = load(fixed/"metadata.json")
        for key in ("manifest","n","size","floor","nms","max_det","split"):
            if meta[key]!=fixed_meta[key]:
                raise ValueError("Different G=1 protocol")
        results.update(model=meta["model"],threshold=cut,learned=measure(rows,cut),
                       fixed_G1=measure(fixed_rows,cut),
                       ap={k:[meta[k],fixed_meta[k]] for k in ("map50","map50_95","ap")})
        save(folder/"summary.json",results)
        write_csv(folder/"class_budgets.csv",[dict(model=name,**r) for name,group in
                  (("AB-G",rows),("G=1",fixed_rows)) for r in class_budgets(group)])
        if digest(weights)!=meta["model"]:
            raise ValueError("Best changed during analysis")
        folder.rename(out)
    print("Gate analysis:",out)


def paired_latency(runs,table,out,data):
    """Rotate the first model per image. Exclude disk I/O, include decoding boxes."""
    import onnxruntime as ort
    from .inference import OnnxModel
    paths = [load(r/"export/sample_paths.json") for r in runs]
    if not paths[0] or any(p!=paths[0] for p in paths):
        raise ValueError("Benchmark samples differ")
    images = paths[0]
    if any(not p.startswith("images/val/") or ".." in Path(p).parts for p in images):
        raise ValueError("Expected validation inputs only")
    models = [OnnxModel(r/"export/model.onnx","detect","cpu") for r in runs]
    cuts = [dict.fromkeys(("fire","smoke"),row["threshold"]) for row in table]
    first = cv2.imread(str(data/images[0]))
    times = [[] for _ in models]
    for m,cut in zip(models,cuts):
        if (m.width,m.height)!=(640,640) or m.classes!=["fire","smoke"]:
            raise ValueError("Unexpected ONNX model")
        for _ in range(10):
            m.detect(first,cut)
    for i,path in enumerate(images):
        frame = cv2.imread(str(data/path))
        for j in range(len(models)):
            k = (i+j)%len(models)
            start = perf_counter()
            models[k].detect(frame,cuts[k])
            times[k].append((perf_counter()-start)*1000)
    for row,ms in zip(table,times):
        row.update(paired_ort=ort.__version__,paired_cpu_p50_ms=float(np.percentile(ms,50)),
                   paired_cpu_p95_ms=float(np.percentile(ms,95)))
    save(out/"paired_cpu.json",dict(samples=images,warmup=10,batch=1,
        latency_ms={r.name:t for r,t in zip(runs,times)}))


def compare(runs,out,data=DATASET,remeasure=False):
    previous = None
    table,budgets = [],[]
    driver = import_module("13_variant")
    for run in runs:
        cache = run/"validation"
        report = load(cache/"analysis/report.json")
        meta = report["metadata"]
        if meta!=load(cache/"metadata.json") or meta["model"]!=digest(run/"run/weights/best.pt"):
            raise ValueError("Model / report mismatch")
        keys = ("split","manifest","n","size","floor","nms","max_det")
        protocol = [meta[k] for k in keys]
        if previous is not None and protocol!=previous:
            raise ValueError("Evaluation protocol mismatch")
        previous = protocol
        rows = predictions(cache,data)
        budgets.extend(dict(model=run.name,**p) for p in class_budgets(rows))
        m = dict(model=run.name,validation_device=meta["device"],**driver.metrics(report))
        for label in ("fire","smoke"):
            m[label+"_ap50_95"] = meta["ap"].get(label,{}).get("ap50_95")
            for size in ("medium","large"):
                key = label+"_"+size+"_recall"
                m[key] = report["points"]["best_f1"][key]
        b = load(run/"export/benchmark.json")
        if (b["model"]!=meta["model"] or b["matching_images"]!=b["samples"]
            or b["max_raw_abs_error"]>.02 or b["manifest"]!=meta["manifest"]
            or b["onnx_sha256"]!=digest(run/"export/model.onnx")
            or b["calibrated_cut"]!=m["threshold"]):
            raise ValueError("Invalid benchmark")
        m.update(params=b["params"],gflops=b["gflops"],cpu=b["cpu"],device=b["device"],
                 ort=b["onnxruntime"],onnx_p50_ms=b[".onnx"]["p50_ms"],onnx_p95_ms=b[".onnx"]["p95_ms"])
        table.append(m)
    out.mkdir(parents=True)
    if remeasure:
        paired_latency(runs,table,out,data)
    write_csv(out/"comparison.csv",table)
    write_csv(out/"class_budgets.csv",budgets)
    print(out)
    for row in table:
        print(row)
