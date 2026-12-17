"""Shared Home-fire split and single-device runtime checks."""
import json
from .common import ROOT, digest

DATASET = ROOT/"01_dataset/home"
LOCK = ROOT/"02_configs/frozen_home.json"


def check_inputs(folder=DATASET,archives=False):
    for path,expected in json.loads(LOCK.read_text()).items():
        p = ROOT/path
        if p.suffix==".zip" and not archives:
            continue
        if p.parent==DATASET:
            if folder is None:
                continue
            p = folder/p.name
        if not p.is_file() or digest(p)!=expected:
            raise ValueError(f"Missing or changed baseline input: {p}")


def hardware(device):
    import torch
    import torchvision
    if device=="auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    result = dict(device=device,torch=torch.__version__,torchvision=torchvision.__version__,
                  cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())
    if device!="cpu":
        if str(device) not in ("0","cuda:0") or not torch.cuda.is_available():
            raise RuntimeError(f"{result}. Need CUDA PyTorch + matching torchvision. "
                               "Select one GPU with CUDA_VISIBLE_DEVICES and --device 0, or use --device cpu.")
        free,total = torch.cuda.mem_get_info(0)
        result.update(device="0",gpu=torch.cuda.get_device_name(0),free_bytes=free,total_bytes=total)
    d = "cpu" if device=="cpu" else "cuda:0"
    torchvision.ops.nms(torch.zeros((1,4),device=d),torch.ones(1,device=d),.5)
    print(result,flush=True)
    return result
