import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"04_outputs"
OUT.mkdir(exist_ok=True)
(OUT/"config/Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.update(YOLO_CONFIG_DIR=str(OUT/"config"), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
                  MPLCONFIGDIR=str(OUT/"config"))


def config(name):
    return yaml.safe_load((ROOT/"02_configs"/(name+".yaml")).read_text(encoding="utf8"))


def save(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()
