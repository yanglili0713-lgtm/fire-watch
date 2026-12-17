import ast
import json
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from datetime import datetime
from time import perf_counter
from .common import ROOT, config, digest
SETTINGS = config("inference")
for task in ("detect","classify"):
    SETTINGS[task] = os.getenv("FIREWATCH_"+task.upper(),SETTINGS[task])

COLORS = {"fire": (39, 104, 255), "smoke": (205, 183, 106)}
NAMES = {"fire": "FIRE", "smoke": "SMOKE"}
ALIASES = {"flame": "fire", "normal": "clear", "no_fire": "clear", "fire_smoke": "fire_smoke"}
THRESHOLDS = SETTINGS["confidence"]


def canonical(value):
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    return ALIASES.get(key, key)


class OnnxModel:
    def __init__(self, path, task, device="cpu"):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider unavailable")
            providers.insert(0,"CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        if self.session.get_providers()[0]!=providers[0]:
            raise RuntimeError("Requested execution provider failed")
        entry = self.session.get_inputs()[0]
        self.input = entry.name
        shape = entry.shape
        if self.session.get_modelmeta().custom_metadata_map.get("task", task) != task:
            raise ValueError(f"Expected an Ultralytics {task} export")
        if len(shape) != 4 or shape[0] != 1 or shape[1] != 3:
            raise ValueError("Expected a static batch-1 NCHW model")
        self.height, self.width = shape[-2:]
        if not all(isinstance(size, int) and size > 0 for size in (self.height, self.width)):
            raise ValueError("Expected static image dimensions")
        raw_names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        if isinstance(raw_names, dict):
            raw_names = [raw_names[i] for i in range(len(raw_names))]
        self.classes = [canonical(name) for name in raw_names]
        allowed = {"fire", "smoke"} if task == "detect" else {"fire", "smoke", "clear", "fire_smoke"}
        required = {"fire", "smoke"} | ({"clear"} if task == "classify" else set())
        if not required <= set(self.classes) <= allowed or len(self.classes) != len(set(self.classes)):
            raise ValueError(f"Expected {', '.join(sorted(required))} classes in model metadata")

    def predict(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        return self.session.run(None, {self.input: tensor})[0]

    def detect(self, image, thresholds=THRESHOLDS):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        pad_l, pad_t = (self.width - new_w) // 2, (self.height - new_h) // 2
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        canvas[pad_t:pad_t + new_h, pad_l:pad_l + new_w] = cv2.resize(image, (new_w, new_h))
        raw = self.predict(canvas)
        if raw.ndim != 3 or raw.shape[:2] != (1, 4 + len(self.classes)):
            raise ValueError("Expected raw YOLO11 output [1, 4 + classes, anchors] with nms=False")
        predictions = raw[0].T
        scores = predictions[:, 4:]
        labels = scores.argmax(axis=1)
        results = []
        for index, label in enumerate(self.classes):
            mask = (labels == index) & (scores[:, index] >= thresholds[label])
            boxes = predictions[mask, :4].copy()
            confs = scores[mask, index]
            if not len(boxes):
                continue
            boxes[:, :2] -= boxes[:, 2:] / 2
            selected = cv2.dnn.NMSBoxes(boxes.tolist(), confs.tolist(), thresholds[label], SETTINGS["iou"])
            for i in np.asarray(selected, dtype=int).ravel():
                x, y, w, h = boxes[i]
                coords = [
                    (x - pad_l) / scale, (y - pad_t) / scale,
                    (x + w - pad_l) / scale, (y + h - pad_t) / scale,
                ]
                x1, y1, x2, y2 = [round(float(np.clip(v, 0, limit)), 1)
                                    for v, limit in zip(coords, (width, height, width, height))]
                if x2 > x1 and y2 > y1:
                    results.append({"label": label, "confidence": float(confs[i]),
                                    "box": [x1, y1, x2, y2]})
        return sorted(results, key=lambda row: -row["confidence"])[:SETTINGS["max_det"]]

    def classify(self, image):
        height, width = image.shape[:2]
        scale = max(self.width / width, self.height / height)
        width, height = max(self.width, int(width * scale)), max(self.height, int(height * scale))
        resized = cv2.resize(image, (width, height))
        x, y = round((width - self.width) / 2), round((height - self.height) / 2)
        scores = self.predict(resized[y:y + self.height, x:x + self.width]).ravel()
        if len(scores) != len(self.classes) or not np.isfinite(scores).all():
            raise ValueError("Unexpected classification output")
        if not np.isclose(scores.sum(), 1.0, atol=1e-3) or (scores < 0).any():
            scores = np.exp(scores - scores.max())
            scores /= scores.sum()
        return sorted(
            ({"label": label, "confidence": float(score)}
             for label, score in zip(self.classes, scores)),
            key=lambda row: -row["confidence"],
        )


class TorchModel(OnnxModel):
    def __init__(self,path,task,device="cpu",size=None):
        import torch
        from ultralytics import YOLO
        yolo = YOLO(str(path))
        if yolo.task != task:
            raise ValueError("Wrong task")
        self.classes = [canonical(c) for c in yolo.names.values()]
        self.height = self.width = size or SETTINGS["size"]
        self.device = device
        self.net = yolo.model.eval().to(device)
        self.torch = torch

    def predict(self,image):
        rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        arr = np.ascontiguousarray(rgb.transpose(2,0,1)[None], dtype=np.float32)/255
        with self.torch.inference_mode():
            out = self.net(self.torch.from_numpy(arr).to(self.device))
        if isinstance(out,tuple):
            out = out[0]
        return out.cpu().numpy()


class Models:
    def __init__(self,settings=SETTINGS):
        self.models, self.sources, self.errors = {}, {}, {}
        self.lock = Lock()
        self.thresholds = settings["confidence"]
        for task in ("detect","classify"):
            try:
                path = ROOT/settings[task]
                if not path.is_file():
                    raise FileNotFoundError(path)
                cls = TorchModel if path.suffix == ".pt" else OnnxModel
                model = cls(path,task,settings["device"])
                expected = {"fire","smoke"} if task=="detect" else {"fire","smoke","clear","fire_smoke"}
                if set(model.classes)!=expected:
                    raise ValueError("Wrong model classes")
                if task=="detect":
                    deployment = path.with_name("deployment.json")
                    if deployment.is_file():
                        spec = json.loads(deployment.read_text(encoding="utf8"))
                        key = "pt" if path.suffix==".pt" else "model"
                        if (spec[key]!=digest(path) or model.width!=model.height or
                            model.width!=spec["size"] or spec["iou"]!=SETTINGS["iou"] or
                            spec["max_det"]!=SETTINGS["max_det"]):
                            raise ValueError("Deployment settings or weights changed")
                        self.thresholds = dict.fromkeys(expected,spec["threshold"])
                    elif path.parent.name=="frozen_home":
                        raise FileNotFoundError(deployment)
                getattr(model,task)(np.zeros((model.height,model.width,3),np.uint8))
                self.models[task] = model
                self.sources[task] = f"{settings[task]}#{digest(path)[:12]}"
            except Exception as exc:
                self.errors[task] = str(exc)

    def run(self, task, image):
        if task in self.errors:
            raise RuntimeError(self.errors[task])
        with self.lock:
            start = perf_counter()
            model = self.models[task]
            rows = model.detect(image,self.thresholds) if task=="detect" else model.classify(image)
            ms = (perf_counter()-start)*1000
        counts = {c:sum(d["label"]==c for d in rows) for c in ("fire","smoke")} if task=="detect" else {}
        return dict(model=self.sources[task], task=task, rows=rows, counts=counts,
                    ms=round(ms,2), time=datetime.now().isoformat(timespec="milliseconds"))


def draw(image, detections):
    display = image.copy()
    for row in detections:
        color = COLORS[row["label"]]
        x1, y1, x2, y2 = (round(v) for v in row["box"])
        text = f"{NAMES[row['label']]} {row['confidence']:.0%}"
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, text, (x1, max(17, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)
    return display


def preview(image, detections):
    display = draw(image, detections)
    height, width = display.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        display = cv2.resize(display, (max(1, round(width * scale)), max(1, round(height * scale))))
    ok, data = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError("Could not encode preview")
    return data.tobytes()
