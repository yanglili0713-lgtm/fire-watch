import base64
from collections import deque
import json
import logging
import math
from threading import Event, Thread
from time import monotonic

import cv2
from .inference import draw
from .temporal import TemporalAlerts

LOG = logging.getLogger("firewatch")


def capture(source):
    if isinstance(source,str) and source.startswith("rtsp://"):
        return cv2.VideoCapture(source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,4000,
                                                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,3000])
    return cv2.VideoCapture(source)


def live(source,stop):
    # Only the latest frame is useful for live inference.
    queue = deque(maxlen=1)
    errors = []
    def read():
        failures = 0
        try:
            while not stop.is_set():
                cap = capture(source)
                try:
                    while not stop.is_set() and cap.isOpened():
                        ok,frame = cap.read()
                        if not ok:
                            break
                        failures = 0
                        queue.append((monotonic(),frame))
                finally:
                    cap.release()
                failures += 1
                if failures>=3:
                    errors.append("无法连接视频源，已重试")
                    return
                stop.wait(1)
        except Exception:
            errors.append("读取实时流失败")
    thread = Thread(target=read,daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            if queue:
                yield queue.popleft()
            elif errors:
                raise RuntimeError(errors[0])
            else:
                stop.wait(.01)
    finally:
        stop.set()
        thread.join(timeout=6)


def offline(cap,fps,stop):
    last = -1
    index = 0
    while not stop.is_set():
        ok,frame = cap.read()
        if not ok:
            break
        pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if not math.isfinite(pts) or pts<=last:
            pts = max(last+1/fps,index/fps)
        yield pts,frame
        last = pts
        index += 1


def process(job,source,media,store,models,stop,latest):
    uid = job["id"]
    is_live = job["source"]!="file"
    state = TemporalAlerts(job["mode"])
    cap = writer = frames = None
    start = monotonic()
    count = 0
    total_ms = 0
    t = 0
    job.update(status="running",model=models.sources["detect"])
    store.put("video",uid,job)
    LOG.info("start %s %s",uid,job["source"])
    try:
        fps = 10
        if is_live:
            frames = live(source,stop)
        else:
            cap = capture(str(source))
            if not cap.isOpened():
                raise RuntimeError("视频无法打开")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps<=0:
                raise ValueError("无有效帧率")
            job.update(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),source_fps=fps)
            frames = offline(cap,fps,stop)
        with (media/f"{uid}.jsonl").open("x") as log:
            for pts,frame in frames:
                tick = monotonic()
                if stop.is_set():
                    break
                t = pts-start if is_live else pts
                result = models.run("detect",frame)
                alert,changes = state.update(t,result["rows"])
                display = draw(frame,result["rows"])
                if not is_live:
                    if writer is None:
                        writer = cv2.VideoWriter(str(media/f"{uid}.webm"),cv2.VideoWriter_fourcc(*"VP80"),
                                                 fps,display.shape[1::-1])
                        if not writer.isOpened():
                            raise RuntimeError("当前 OpenCV 不支持 VP8")
                    writer.write(display)
                for event in changes:
                    if event["status"]=="active":
                        image = event["id"]+".jpg"
                        if not cv2.imwrite(str(media/image),display):
                            raise RuntimeError("告警截图写入失败")
                        event.update(task_id=uid,source=job["source"],snapshot="/media/"+image,model=result["model"])
                    store.put("alarms",event["id"],event)
                count += 1
                if state.current and count%10==0:
                    store.put("alarms",state.current["id"],state.current)
                scale = min(1,800/display.shape[1])
                small = cv2.resize(display,None,fx=scale,fy=scale)
                jpg = cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,78])[1]
                delay = (monotonic()-(pts if is_live else tick))*1000
                total_ms += delay
                job.update(frames=count,t=t,fps=count/(monotonic()-start),alert=alert,
                           latency_ms=delay,mean_latency_ms=total_ms/count,ms=result["ms"],counts=result["counts"])
                log.write(json.dumps(dict(result,t=t,frame=count,alert=alert,latency_ms=delay))+"\n")
                latest[uid] = dict(job,preview=base64.b64encode(jpg).decode())
                if count==1 or count%10==0:
                    store.put("video",uid,job)
        if not count and not stop.is_set():
            raise ValueError("没有可解码的视频帧")
        job["status"] = "stopped" if stop.is_set() else "done"
        if not is_live and count:
            if not stop.is_set() and job["total"]>count+1:
                raise RuntimeError("视频提前结束，检查文件完整性")
            job["result"] = "/media/"+uid+".webm"
    except Exception as exc:
        job.update(status="failed",error=str(exc) if not is_live else "实时视频源或推理失败，请检查连接和模型")
        LOG.error("task %s failed: %s",uid,job["error"])
    finally:
        if frames is not None:
            frames.close()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        ended = state.finish(t,job["status"])
        if ended:
            store.put("alarms",ended["id"],ended)
        job.update(timeline="/media/"+uid+".jsonl" if count else None)
        store.put("video",uid,job)
        latest.pop(uid,None)
        LOG.info("finish %s %s frames=%d",uid,job["status"],count)
