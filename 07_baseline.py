"""Home-fire YOLO11n baseline. Never invoke the final test automatically."""
import argparse
from pathlib import Path
import subprocess
import sys

from firewatch.common import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name",default="home640")
    p.add_argument("--device",choices=["auto","cpu","0"],default="auto")
    p.add_argument("--workers",type=int)
    p.add_argument("--batch",type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--resume",type=Path)
    mode.add_argument("--post",action="store_true",help="Continue evaluation of a completed run")
    a = p.parse_args()
    if not a.name or Path(a.name).name!=a.name or a.name=="..":
        p.error("invalid name")
    if a.batch is not None and (a.batch<1 or a.resume):
        p.error("use positive --batch only for a new run")
    if a.workers is not None and a.workers<0:
        p.error("workers must be nonnegative")
    run = ROOT/"03_experiments"/a.name
    if not a.check and not a.post and run.exists():
        p.error("Use a new --name. For completed training use --post.")
    def execute(*args):
        print(">",*args,flush=True)
        ret = subprocess.run([sys.executable,"-u","-X","utf8",*args],cwd=ROOT)
        if ret.returncode:
            raise SystemExit(ret.returncode)

    execute("01_prepare.py")
    execute("12_freeze.py","check","--device",a.device)
    if a.check:
        return
    if not a.post:
        options = []
        for key in ("batch","workers","resume"):
            value = getattr(a,key)
            if value is not None:
                options += ["--"+key,str(value)]
        execute("02_train.py","--name",a.name,"--device",a.device,*options)
    val = run/"validation"
    report = val/"analysis/report.json"
    if not (val/"metadata.json").exists():
        execute("10_validate.py",run,val,"--device",a.device)
    if not report.exists():
        execute("11_analyze.py",val)
    if not (run/"export/benchmark.json").exists():
        execute("04_export.py",run,"--validation",report,"--samples","100","--warmup","10")
    execute("12_freeze.py","seal",run)
    print("Review",val/"analysis/report.md",run/"export/benchmark.json")


if __name__=="__main__":
    main()
