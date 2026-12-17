import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from io import BytesIO
import logging
import os
from pathlib import Path
from threading import Event, Lock
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .common import OUT, ROOT, config
from .inference import Models, SETTINGS, preview
from .store import Store
from .video import process

DATA = Path(os.getenv("FIREWATCH_DATA",OUT/"service")).resolve()
MEDIA = DATA/"media"
FRONT = ROOT/"05_frontend"
MEDIA.mkdir(exist_ok=True,parents=True)
LOG = logging.getLogger("firewatch")
PORT = int(os.getenv("FIREWATCH_PORT","8765"))
ORIGINS = [f"http://localhost:{PORT}",f"http://127.0.0.1:{PORT}"]
VIDEO = {".mp4",".mov",".webm",".avi",".mkv",".m4v"}


@asynccontextmanager
async def lifespan(app):
    handler = logging.FileHandler(DATA/"service.log",encoding="utf8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    s.store = Store(DATA/"records.sqlite3")
    s.models = Models()
    for task,version in s.models.sources.items():
        s.store.put("models",version,dict(task=task,version=version))
    LOG.info("loaded %s errors %s",s.models.sources,s.models.errors)
    s.pool = ThreadPoolExecutor(1)
    s.lock,s.jobs,s.latest = Lock(),{},{}
    try:
        yield
    finally:
        for stop,future in s.jobs.values():
            stop.set()
        s.pool.shutdown(wait=True)
        s.store.engine.dispose()
        s.models = None
        LOG.removeHandler(handler)
        handler.close()


app = FastAPI(title="Fire Watch · 火情检测",version="1.1",lifespan=lifespan)
s = app.state
app.add_middleware(CORSMiddleware,allow_origins=ORIGINS,allow_methods=["GET","POST","PATCH"],allow_headers=["*"])
app.mount("/media",StaticFiles(directory=MEDIA),name="media")
app.mount("/assets",StaticFiles(directory=FRONT),name="assets")


@app.middleware("http")
async def limit(request,call_next):
    if request.method in ("POST","PATCH"):
        if request.headers.get("origin") not in [None,*ORIGINS]:
            return JSONResponse({"detail":"不允许跨站写入"},403)
        size = request.headers.get("content-length","")
        if not size.isdigit():
            return JSONResponse({"detail":"需要 Content-Length"},411)
        mb = SETTINGS["video_mb"] if request.url.path=="/api/video/upload" else 5*SETTINGS["image_mb"]
        if int(size)>(mb+1)*1024**2:
            return JSONResponse({"detail":"上传过大"},413)
    return await call_next(request)


@app.get("/",include_in_schema=False)
def index():
    return FileResponse(FRONT/"index.html")


@app.get("/vue.js",include_in_schema=False)
def vue():
    vendor = FRONT/"vendor"
    path = vendor/"vue.global.prod.js"
    return FileResponse(path if path.exists() else vendor/"vue.min.js")


@app.get("/api/health")
@app.get("/api/models")
def health():
    return dict(ready=not s.models.errors,models=s.models.sources,errors=s.models.errors)


@app.get("/api/config")
def settings():
    return dict(inference=dict(SETTINGS,confidence=s.models.thresholds),alarm=config("alarm"))


@app.get("/api/statistics")
def statistics():
    today = date.today().isoformat()
    return dict(today=today,**{k:s.store.count(k,today) for k in ("images","alarms","video")})


def require(task):
    if task not in s.models.models:
        raise HTTPException(503,s.models.errors[task])


def infer(task,file):
    require(task)
    data = file.file.read(SETTINGS["image_mb"]*1024**2+1)
    if len(data)>SETTINGS["image_mb"]*1024**2:
        raise HTTPException(413,"图片过大")
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in ("JPEG","PNG","WEBP","BMP") or im.width*im.height>24000000:
                raise ValueError()
            im.verify()
        image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError()
    except Exception:
        raise HTTPException(415,"仅接受有效 JPG、PNG、WebP、BMP，最多 2400 万像素")
    try:
        result = s.models.run(task,image)
        uid = uuid4().hex
        (MEDIA/(uid+".jpg")).write_bytes(preview(image,result["rows"] if task=="detect" else []))
        result.update(id=uid,image="/media/"+uid+".jpg")
        s.store.put("images",uid,result)
        LOG.info("%s %s %.2fms",task,uid,result["ms"])
        return result
    except Exception as exc:
        LOG.exception("inference failed")
        raise HTTPException(500,"推理或保存失败，请检查服务日志") from exc


@app.post("/api/{task}/image")
def single(task:Literal["detect","classify"],file:UploadFile):
    return infer(task,file)


@app.post("/api/{task}/batch")
def batch(task:Literal["detect","classify"],files:list[UploadFile]):
    if not 1<=len(files)<=5:
        raise HTTPException(422,"每次最多五张")
    return [infer(task,file) for file in files]


@app.post("/api/video/upload")
def upload(file:UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO:
        raise HTTPException(415,"视频格式不支持")
    path = MEDIA/(uuid4().hex+ext)
    try:
        with path.open("xb") as f:
            while chunk:=file.file.read(1024**2):
                if f.tell()+len(chunk)>SETTINGS["video_mb"]*1024**2:
                    raise HTTPException(413,"视频过大")
                f.write(chunk)
        cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened() or not cap.read()[0] or cap.get(cv2.CAP_PROP_FPS)<=0:
                raise HTTPException(415,"视频无法解码")
        finally:
            cap.release()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return dict(file=path.name,url="/media/"+path.name)


class Source(BaseModel):
    file:str|None = None
    camera:int|None = Field(None,ge=0,le=16)
    rtsp:str|None = None
    mode:Literal["single","temporal"] = "temporal"


class Stop(BaseModel):
    task_id:str


@app.post("/api/video/start")
def start(item:Source):
    require("detect")
    if sum(v is not None for v in (item.file,item.camera,item.rtsp))!=1:
        raise HTTPException(422,"请选择一个视频源")
    if item.file is not None:
        path = Path(item.file)
        if path.name!=item.file or path.suffix not in VIDEO or not (MEDIA/path).is_file():
            raise HTTPException(404,"请先上传视频")
        source,name = MEDIA/path,"file"
    elif item.rtsp is not None:
        try:
            address = urlsplit(item.rtsp)
            host, port = address.hostname, address.port
        except ValueError:
            raise HTTPException(422,"RTSP 地址或端口格式错误")
        if not item.rtsp.startswith("rtsp://") or not host or port==0:
            raise HTTPException(422,"需要 rtsp:// 地址")
        source,name = item.rtsp,"rtsp://"+host
    else:
        source,name = item.camera,f"camera:{item.camera}"
    with s.lock:
        s.jobs = {k:v for k,v in s.jobs.items() if not v[1].done()}
        if s.jobs:
            raise HTTPException(409,"已有视频任务运行中")
        uid = uuid4().hex
        job = dict(id=uid,status="queued",source=name,file=item.file,mode=item.mode,frames=0)
        s.store.put("video",uid,job)
        stop = Event()
        future = s.pool.submit(process,job,source,MEDIA,s.store,s.models,stop,s.latest)
        s.jobs[uid] = stop,future
    return dict(task_id=uid)


@app.post("/api/video/stop")
def stop(item:Stop):
    with s.lock:
        pair = s.jobs.get(item.task_id)
        if not pair or pair[1].done():
            raise HTTPException(409,"任务未运行")
        pair[0].set()
    return dict(status="stopping")


def record(key,uid):
    rows = s.store.find(key,uid=uid)
    if not rows:
        raise HTTPException(404,"找不到记录")
    return rows[0]


@app.get("/api/video/status/{task_id}")
@app.get("/api/video/result/{task_id}")
def video(task_id:str):
    return record("video",task_id)


@app.websocket("/ws/detection/{task_id}")
async def monitor(ws:WebSocket,task_id:str):
    if ws.headers.get("origin") not in [None,*ORIGINS]:
        return await ws.close(code=1008)
    await ws.accept()
    try:
        while True:
            row = s.latest.get(task_id) or await asyncio.to_thread(video,task_id)
            await ws.send_json(row)
            if row["status"] not in ("running","queued"):
                await ws.close()
                return
            await asyncio.sleep(.15)
    except WebSocketDisconnect:
        return
    except HTTPException:
        await ws.close(code=1008)


@app.get("/api/alarms")
def alarms(since:str|None=None,until:str|None=None,label:Literal["fire","smoke"]|None=None,
           status:str|None=None,task_id:str|None=None):
    return s.store.find("alarms",since=since,until=until,label=label,status=status,task_id=task_id)


@app.get("/api/records")
def records(since:str|None=None,until:str|None=None,label:Literal["fire","smoke","clear","fire_smoke"]|None=None):
    return s.store.find("images",since=since,until=until,label=label)


@app.get("/api/alarms/{uid}")
def alarm(uid:str):
    return record("alarms",uid)


class Review(BaseModel):
    status:Literal["pending","confirmed","dismissed"]


@app.patch("/api/alarms/{uid}")
def review(uid:str,change:Review):
    alarm(uid)
    s.store.review(uid,change.status)
    return alarm(uid)
