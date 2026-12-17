import importlib.util
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import cv2
import pytest
from fastapi.testclient import TestClient

from firewatch.common import OUT,ROOT
from firewatch.temporal import TemporalAlerts
from firewatch.audit import clean
from firewatch.metrics import metrics,calibrate

TEST = OUT/"tests"/uuid4().hex
os.environ["FIREWATCH_DATA"] = str(TEST)
# Historical ONNX only for API and state-machine integration, never for Home metrics.
os.environ.setdefault("FIREWATCH_DETECT","03_experiments/dev_pilot/export/model.onnx")
from firewatch.app import app
DATA = ROOT/"01_dataset/home"


def test_data():
    rows = [json.loads(l) for l in (DATA/"manifest.jsonl").read_text().splitlines()]
    for key in ("sha256","group"):
        sets = [{r[key] for r in rows if r["path"].startswith(k+"/")} for k in ("train","val","test")]
        assert sum(map(len,sets))==len(set.union(*sets))
    assert [sum(r["path"].startswith(s+"/") for r in rows) for s in ("train","val","test")]==[3162,1093,1300]
    assert all((DATA/"images"/r["path"]).exists() and (DATA/"labels"/r["path"]).with_suffix(".txt").exists() for r in rows)
    assert clean("1 1 .4 .2 .1")[1]["clipped"]==1
    for label in ("2 0 0 0 0","1 .1 .1 0 0","0 .2 nan .1 .1"):
        with pytest.raises(ValueError):
            clean(label)


def test_metrics():
    pred = dict(label="fire",box=[0,0,10,10],confidence=.6)
    records = [([("fire",pred["box"],True)],[pred]),([],[pred])]
    m = metrics(records,dict(fire=.5))
    assert m["false_positive"]==1 and m["small_recall"]==1 and m["precision"]==.5
    assert calibrate(records)["confidence"]["fire"]==.61


def test_states():
    fire = [dict(label="fire",confidence=.8)]
    state = TemporalAlerts()
    assert state.update(0,fire)[0]["state"]=="SUSPECTED"
    assert not state.update(.2,fire)[1]
    assert state.update(.5,fire)[1][0]["confirmed"]==.5
    assert not state.update(.8,fire)[1]
    assert state.update(1,[])[0]["state"]=="RECOVERING"
    assert not state.update(1.1,fire)[1]
    assert state.update(3,[])[1][0]["status"]=="closed"
    for t in (3.1,3.4,3.7):
        assert not state.update(t,fire)[1]
    assert TemporalAlerts("single").update(0,fire)[1]


@pytest.fixture(scope="module")
def client():
    from offline_loop import make_loop
    opts = {"loop_factory":make_loop} if os.getenv("FIREWATCH_OFFLINE_TEST") else {}
    with TestClient(app,backend_options=opts) as c:
        assert c.get("/api/health").json()["ready"]
        yield c


def test_api(client):
    assert "Fire Watch" in client.get("/").text
    for path in ("vue.js","assets/app.js","docs","openapi.json","api/models","api/statistics","api/config"):
        assert client.get("/"+path).status_code==200
    assert client.post("/api/detect/image",files=dict(file=("x.png",b"bad"))).status_code==415
    assert client.post("/api/video/start",json={"file":"../x.mp4"}).status_code==404
    for kind in ("detect","classify"):
        file = ("trial.jpg",next((DATA/"images/val/fire").glob("*.jpg")).read_bytes(),"image/jpeg")
        row = client.post(f"/api/{kind}/image",files={"file":file}).json()
        assert client.get(row["image"]).status_code==200 and row["ms"]>0
        assert len(client.post(f"/api/{kind}/batch",files=[("files",file)]*2).json())==2
    assert len(client.get("/api/records").json())==6


def test_video_websocket_and_stop(client):
    # Software fixture only, made by repeating one real validation image.
    for f in sorted((DATA/"images/val/fire_smoke").glob("*.jpg")):
        image = cv2.resize(cv2.imread(str(f)),(480,320))
        if any(r["confidence"]>.55 for r in app.state.models.run("detect",image)["rows"]):
            break
    clip = TEST/"fixture.avi"
    w = cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*"MJPG"),10,(480,320))
    assert w.isOpened()
    for _ in range(24):
        w.write(image)
    w.release()
    name = client.post("/api/video/upload",files={"file":("f.avi",clip.read_bytes())}).json()["file"]
    for stop in (False,True):
        uid = client.post("/api/video/start",json={"file":name}).json()["task_id"]
        with client.websocket_connect("/ws/detection/"+uid) as ws:
            while True:
                row = ws.receive_json()
                if row["status"] not in ("queued","running"):
                    break
                if stop and row.get("frames",0)>0:
                    assert client.post("/api/video/stop",json={"task_id":uid}).status_code==200
                    break
        for _ in range(100):
            row = client.get("/api/video/result/"+uid).json()
            if row["status"] not in ("queued","running"):
                break
            time.sleep(.05)
        if stop:
            assert row["status"]=="stopped"
        else:
            assert row["status"]=="done" and row["frames"]==24
            assert len(client.get(row["timeline"]).text.splitlines())==24
            cap = cv2.VideoCapture(str(TEST/row["result"].lstrip("/")))
            assert sum(1 for _ in iter(lambda:cap.read()[0],False))==24
            cap.release()
            events = client.get("/api/alarms?task_id="+uid).json()
            assert len(events)==1
            e = events[0]
            assert client.get(e["snapshot"]).status_code==200
            assert client.patch("/api/alarms/"+e["id"],json={"status":"confirmed"}).json()["review"]=="confirmed"
            assert client.get("/api/alarms?status=confirmed&label="+e["labels"][0]).json()
    original = TEST/"media"/name
    original.rename(TEST/"released.avi")
    print("isolated software test",TEST)


def test_home_validation_api(client):
    for file in sorted((DATA/"images/val/fire_smoke").glob("*.jpg")):
        if app.state.models.run("detect",cv2.imread(str(file)))["counts"]["fire"]:
            break
    posted = {"file":(file.name,file.read_bytes(),"image/jpeg")}
    det = client.post("/api/detect/image",files=posted).json()
    assert det["rows"] and len(det["rows"][0]["box"])==4
    assert all(0<=d["confidence"]<=1 for d in det["rows"])
    assert sum(det["counts"].values())==len(det["rows"])
    assert client.get(det["image"]).headers["content-type"].startswith("image/jpeg")
    cls = client.post("/api/classify/image",files=posted).json()
    assert len(cls["rows"])==4 and abs(sum(r["confidence"] for r in cls["rows"])-1)<1e-4
    assert client.get("/api/records?label=fire").json()
    assert client.post("/api/video/start",json={"rtsp":"rtsp://[broken"}).status_code==422
    assert client.post("/api/video/start",json={"camera":0,"rtsp":"rtsp://host"}).status_code==422
    assert client.post("/api/video/upload",files={"file":("bad.mp4",b"not video")}).status_code==415
    assert client.post("/api/detect/image",files=posted,headers={"Origin":"http://invalid.local"}).status_code==403
    assert client.get("/api/video/status/missing").status_code==404
    assert client.get("/api/alarms/missing").status_code==404
    assert client.get("/api/statistics").json()["images"]>=2
    print("real validation image",file.name,det["counts"],cls["rows"][0])


def test_two_modes_synthetic_clip(client):
    # Still-image sequence used only to exercise software states.
    fire = cv2.resize(cv2.imread(str(next((DATA/"images/val/fire_smoke").glob("*.jpg")))),(480,320))
    model = app.state.models
    def confident(frame):
        return any(r["confidence"]>.55 for r in model.run("detect",frame)["rows"])
    if not confident(fire):
        for file in sorted((DATA/"images/val/fire_smoke").glob("*.jpg")):
            fire = cv2.resize(cv2.imread(str(file)),(480,320))
            if confident(fire):
                break
    for file in sorted((DATA/"images/val/clear").glob("*.jpg")):
        clear = cv2.resize(cv2.imread(str(file)),(480,320))
        if not model.run("detect",clear)["rows"]:
            break
    video = TEST/"states_fixture.avi"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(480,320))
    for frame,n in ((fire,15),(clear,22)):
        for _ in range(n):
            writer.write(frame)
    writer.release()
    name = client.post("/api/video/upload",files={"file":("states.avi",video.read_bytes())}).json()["file"]
    for mode in ("single","temporal"):
        uid = client.post("/api/video/start",json={"file":name,"mode":mode}).json()["task_id"]
        assert client.post("/api/video/start",json={"file":name}).status_code==409
        updates = []
        with client.websocket_connect("/ws/detection/"+uid) as ws:
            for _ in range(200):
                row = ws.receive_json()
                if row["status"] not in ("queued","running"):
                    break
                if row.get("preview"):
                    updates.append(row["frames"])
        assert row["status"]=="done" and row["frames"]==37 and updates
        events = client.get("/api/alarms?task_id="+uid).json()
        assert len(events)==1 and events[0]["reason"]=="recovered"
        assert client.get("/api/alarms/"+events[0]["id"]).json()["status"]=="closed"
        timeline = [json.loads(l) for l in client.get(row["timeline"]).text.splitlines()]
        states = {r["alert"]["state"] for r in timeline}
        assert {"CONFIRMED","RECOVERING","NORMAL"}<=states
        assert ("SUSPECTED" in states)==(mode=="temporal")
        assert timeline[-1]["alert"]["state"]=="NORMAL"
        print("fixture",mode,uid,"frames",len(timeline),"WS",updates,"events",len(events),sorted(states))
