"""Metric and freeze invariants, independent of the browser."""
from importlib import import_module
import json
from pathlib import Path

import pytest
from firewatch.common import ROOT
from firewatch.diagnostics import ERRORS, match, measure, errors, size, sweep
from firewatch.protocol import DATASET, check_inputs


def row(gt,pred):
    item = dict(gt=gt,pred=pred)
    item["pairs"] = match(item)
    return item


def test_denominators():
    fire = dict(label="fire",area=.009,box=[0,0,10,10])
    smoke = dict(fire,label="smoke",area=.01)
    a,b = dict(fire,confidence=.5),dict(smoke,confidence=.9)
    rows = [row([],[]),row([],[a]),row([smoke],[a]),row([fire],[b]),row([fire,smoke],[b,a])]
    m = measure(rows,.5)
    assert (m["background_fpr"],m["no_fire_fpr"],m["no_smoke_fpr"])==(.5,2/3,1/3)
    assert (m["tp"],m["fn"],m["fp"])==(2,2,3)
    assert m["fire_small_recall"]==.5 and m["smoke_small_recall"] is None
    assert size(smoke)=="medium" and size(dict(smoke,area=.09))=="large"
    assert ERRORS[5] in {k for k,_,_ in errors(rows[2],.5)}
    _,points = sweep(rows)
    assert points["fpr_1"]["threshold"]==.51


def test_greedy():
    g = dict(label="fire",box=[0,0,10,10],area=.01)
    pred = dict(g,confidence=.4)
    high = dict(g,confidence=.9,box=[0,0,5,10])
    r = row([g],[pred,high])
    assert r["pairs"]==[(1,0),(0,None)]
    assert measure([r],.5)["tp"]==1
    r = row([g],[pred,dict(high,box=[0,0,4,10])])
    assert {e[0] for e in errors(r,.5)}=={ERRORS[i] for i in (1,6,7,8)}


def test_frozen():
    check_inputs()
    with pytest.raises(ValueError):
        import_module("12_freeze").freeze(ROOT/"03_experiments/dev_pilot")
    rows = [json.loads(l) for l in (DATASET/"manifest.jsonl").read_text().splitlines()]
    assert len(rows)==5555
    from firewatch.home import CONFIG
    import yaml
    assert yaml.safe_load((DATASET/"detect.yaml").read_text())==CONFIG
    assert CONFIG["names"]=={0:"fire",1:"smoke"}
    assert sum(r["category"]=="clear" and r["path"].startswith("val/") for r in rows)==33
