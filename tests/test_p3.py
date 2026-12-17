"""Small CPU tests for identical initialization, trainable branches and reporting."""
import copy
from importlib import import_module
import json
from pathlib import Path

import pytest
import torch
from firewatch.common import ROOT
from firewatch.p3 import attach
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

driver = import_module("13_variant")


@pytest.fixture(scope="module")
def detector():
    source = YOLO(str(ROOT/"models/yolo11n.pt")).model
    net = DetectionModel(source.yaml.copy(),nc=2,verbose=False)
    net.load(source,verbose=False)
    return net.eval()


@pytest.mark.parametrize("mode,added",[("A",4480),("B",5376),("AB",9856)])
def test_p3(detector,mode,added):
    rng = torch.random.get_rng_state()
    model = attach(copy.deepcopy(detector),mode).eval()
    assert torch.equal(rng,torch.random.get_rng_state())
    def count(net):
        return sum(p.numel() for p in net.parameters())
    assert count(model)-count(detector)==added
    x = torch.randn(1,3,640,640)
    with torch.no_grad():
        out = model(x)[0]
        assert out.shape==(1,6,8400) and torch.equal(out,detector(x)[0])
    fusion = model.model[16]
    block = fusion.original.cv1.conv.in_channels
    previous = torch.randn(2,block,12,12)
    inputs = [previous,torch.randn(2,64,24,24)] if "A" in mode else previous
    fusion.train()
    opt = torch.optim.SGD(fusion.parameters(),lr=.1)
    for step in range(2):
        opt.zero_grad()
        fusion(inputs).square().mean().backward()
        for branch in (fusion.detail,fusion.context):
            if branch is not None:
                grad = branch.mix[-1].weight.grad if step==0 else next(branch.parameters()).grad
                assert torch.isfinite(grad).all() and grad.abs().sum()>0
        opt.step()


def test_interim(tmp_path):
    (tmp_path/"run").mkdir()
    (tmp_path/"run/results.csv").write_text("epoch,metrics/mAP50-95(B),lr/pg2\n1,.3,.001\n2,.4,")
    assert driver.history(tmp_path)=={1:.3}


def test_mismatch(tmp_path):
    (tmp_path/"protocol.json").write_text(json.dumps(dict(variant={"mode":"A"})))
    with pytest.raises(ValueError,match="architecture"):
        driver.read_protocol(tmp_path,driver.variant("AB"))
