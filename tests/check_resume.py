"""Isolated two-epoch integration check on 16 training and 8 validation images."""
from argparse import Namespace
import csv
import importlib
import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from firewatch.common import ROOT,OUT,digest
from firewatch.protocol import DATASET


def main(mode=None):
    runner = importlib.import_module("02_train")
    extra = {}
    if mode:
        from functools import partial
        from firewatch.p3 import VariantTrainer
        extra = dict(trainer=partial(VariantTrainer, variant_mode=mode),
                     variant=dict(mode=mode, fixture=True))
    work = OUT/"home"/"resume_check"/uuid4().hex
    print("Fixture only:",work)
    small = work/"01_dataset/home"
    small.mkdir(parents=True)
    (work/"02_configs").mkdir()
    shutil.copy2(ROOT/"02_configs/home.yaml",work/"02_configs/home.yaml")
    shutil.copy2(DATASET/"detect.yaml",small/"detect.yaml")
    rows = [json.loads(line) for line in (DATASET/"manifest.jsonl").read_text().splitlines()]
    with (small/"manifest.jsonl").open("x") as f:
        for split,n in (("train",4),("val",2)):
            for label in ("fire","clear","smoke","fire_smoke"):
                samples = [r for r in rows if r["path"].startswith(split+"/"+label+"/")][:n]
                for r in samples:
                    f.write(json.dumps(r)+"\n")
                    for kind in ("images","labels"):
                        rel = Path(kind)/r["path"]
                        if kind=="labels":
                            rel = rel.with_suffix(".txt")
                        (small/rel).parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(DATASET/rel,small/rel)
    runner.ROOT = work
    opts = Namespace(config="home",task="detect",mode="home",scratch=False,weights=ROOT/"models/yolo11n.pt",
                     resume=None,epochs=2,batch=2,device="cpu",workers=0)
    first,second = work/"first",work/"resumed"
    first.mkdir()
    (first/"PAUSE").touch()
    try:
        runner.train(opts,first,**extra)
    except SystemExit as ex:
        assert ex.code==75
    else:
        raise AssertionError("PAUSE ignored")
    opts.resume = first/"run/weights/last.pt"
    opts.weights = opts.epochs = opts.batch = None
    old = digest(opts.resume)
    second.mkdir()
    runner.train(opts,second,**extra)
    assert old==digest(opts.resume)
    for file in ("results.csv","epoch_seconds.csv"):
        with (second/"run"/file).open() as f:
            assert [int(r[0]) for r in list(csv.reader(f))[1:]]==[1,2]
    assert (second/"run/weights/best.pt").is_file()
    if mode:
        from ultralytics import YOLO
        assert YOLO(str(second/"run/weights/best.pt")).model.model[16].mode==mode
    print("PASS: original checkpoint unchanged, history and epochs restored")
    # Keep all fixture artifacts outside 03_experiments. No final test or sealing.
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
    print("PASS: fixture validation, error analysis, ONNX parity")


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--variant",choices=["A","B","AB"])
    main(parser.parse_args().variant)
