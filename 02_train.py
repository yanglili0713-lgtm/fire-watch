import argparse
import csv
import time
import json
from datetime import datetime
import shutil
import subprocess
import sys
from pathlib import Path

from firewatch.common import ROOT, config, digest, save


def train(args, folder, *, trainer=None, variant=None):
    import torch
    import ultralytics
    if (trainer is None) != (variant is None):
        raise ValueError("Specify both the variant and its trainer")
    from ultralytics import YOLO

    if args.mode=="home":
        from firewatch.protocol import check_inputs
        check_inputs()
    params = config(args.config)
    for key in ("device","batch","epochs","workers"):
        if getattr(args,key) is not None:
            params[key] = getattr(args,key)
    from firewatch.protocol import hardware
    environment = hardware(params["device"])
    params["device"] = environment["device"]
    if params["device"]!="cpu":
        if args.batch is None and not args.resume:
            # AutoBatch profiles the model. Reserve headroom on a shared card.
            free_fraction = environment["free_bytes"]/environment["total_bytes"]
            params["batch"] = round(.6*free_fraction,4)
            if params["batch"]<.05:
                raise RuntimeError("Insufficient free GPU memory for AutoBatch")
        if args.workers is None:
            params["workers"] = 4
    save(folder/"environment.json",environment)
    dataset = ROOT/"01_dataset"/args.mode
    detect = args.task == "detect"
    data = dataset/("detect.yaml" if detect else "images")
    base = "yolo11n" if detect else "yolo11n-cls"
    weights = args.weights or ROOT/"models"/(base+".pt")
    src = args.resume or (None if args.scratch else weights)
    if src and not src.is_file():
        raise FileNotFoundError(f"{src} missing. Use --scratch for random initialization.")
    params.update(data=str(data),project=str(folder),name="run",pretrained=bool(src))
    from firewatch.integrity import verify
    print("Verified images:", verify(dataset),flush=True)
    shutil.copy2(ROOT/"02_configs"/(args.config+".yaml"),folder/"train.yaml")
    manifest = dataset/"manifest.jsonl"
    initial = src
    initial_weights = digest(src) if src else None
    if args.resume:
        previous = args.resume.resolve().parents[1]
        old_protocol = previous.parent/"protocol.json"
        prior = json.loads(old_protocol.read_text(encoding="utf8"))
        if prior["manifest"]!=digest(manifest) or prior["mode"]!=args.mode:
            raise ValueError("Cannot resume on a different manifest")
        if prior.get("variant") != variant:
            raise ValueError("Resume requires identical architecture and implementation")
        initial_weights = prior.get("initial_weights",prior["sha256"])
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["epoch"] < 0 or not checkpoint.get("optimizer"):
            raise ValueError("Finished weights cannot resume. Use --post after training.")
        old = checkpoint["train_args"]
        if old["task"]!=args.task:
            raise ValueError("Resume requires the same task and data")
        old.update(project=str(folder),name="run",save_dir=str(folder/"run"),data=str(data),exist_ok=True)
        params = {**old,"device":params["device"],"workers":params["workers"]}
        src = folder/"resume.pt"
        torch.save(checkpoint,src)
        (folder/"run/weights").mkdir(parents=True)
        if (previous.parent/"batch.csv").exists():
            shutil.copy2(previous.parent/"batch.csv",folder/"batch.csv")
        for file in ("results.csv","weights/best.pt","epoch_seconds.csv"):
            if (previous/file).exists():
                shutil.copy2(previous/file,folder/"run"/file)
    save(folder/"protocol.json", dict(task=args.task,mode=args.mode,params=params,variant=variant,
         manifest=digest(manifest),initial_weights=initial_weights,init=str(initial or base+".yaml"),sha256=digest(initial) if initial else None,
         torch=torch.__version__,ultralytics=ultralytics.__version__,resume=bool(args.resume)))
    model = YOLO(str(src or base+".yaml"))
    if model.task != args.task:
        raise ValueError("model task mismatch")
    print("initial classes",model.names,flush=True)
    def epoch_start(trainer):
        trainer.fw_start = time.perf_counter()
        actual = folder/"batch.csv"
        with actual.open("a",newline="") as f:
            w = csv.writer(f)
            if not f.tell():
                w.writerow(["epoch","batch"])
            w.writerow([trainer.epoch+1,trainer.batch_size])

    def pause(trainer):
        timing = folder/"run/epoch_seconds.csv"
        with timing.open("a",newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["epoch","elapsed_seconds"])
            writer.writerow([trainer.epoch+1,round(time.perf_counter()-trainer.fw_start,3)])
        if (folder/"PAUSE").exists() and trainer.epoch+1<trainer.epochs and not trainer.stop:
            print("Paused after checkpoint", trainer.last,flush=True)
            raise SystemExit(75)
    model.add_callback("on_train_epoch_start",epoch_start)
    model.add_callback("on_model_save",pause)
    if args.resume:
        model.train(trainer=trainer,resume=True,device=params["device"],workers=params["workers"])
    else:
        model.train(trainer=trainer,**params)
    print("best", model.trainer.best,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task",choices=["detect","classify"],default="detect")
    p.add_argument("--mode",choices=["home"],default="home")
    p.add_argument("--config")
    for arg in ("batch","workers","epochs"):
        p.add_argument("--"+arg,type=int)
    p.add_argument("--device")
    p.add_argument("--name")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--weights",type=Path)
    init.add_argument("--resume",type=Path)
    init.add_argument("--scratch",action="store_true")
    p.add_argument("--child",type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    a.config = a.config or "home"
    if a.task=="detect" and (a.scratch or a.weights or a.config!="home" or a.epochs is not None):
        p.error("The Home-fire baseline requires the pinned weights and home.yaml")
    if a.batch is not None and a.batch<1:
        p.error("Batch must be positive, omit it for automatic sizing")
    if a.resume and (a.epochs or a.batch):
        p.error("Resume inherits epochs and batch from checkpoint")
    if a.child:
        train(a,a.child)
    else:
        name = a.name or datetime.now().strftime(f"{a.task}_{a.mode}_%Y%m%d_%H%M%S")
        if not name or Path(name).name != name or name=="..":
            p.error("invalid name")
        folder = ROOT/"03_experiments"/name
        folder.mkdir(parents=True)
        print(folder,flush=True)
        with (folder/"train.log").open("xb") as log:
            with subprocess.Popen([sys.executable,"-u","-X","utf8",*sys.argv,"--child",str(folder)],
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line.decode("utf8",errors="replace"),end="",flush=True)
                sys.exit(proc.wait())
