"""Run local PT/ONNX inference without starting an HTTP server."""
import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from firewatch.common import OUT,save
from firewatch.inference import Models,SETTINGS,draw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images",type=Path,nargs="+")
    p.add_argument("--task",default="detect",choices=["detect","classify"])
    p.add_argument("--model",type=Path)
    p.add_argument("--device",default=SETTINGS["device"])
    a = p.parse_args()
    opts = dict(SETTINGS,device=a.device)
    if a.model:
        opts[a.task] = str(a.model.resolve())
    models = Models(opts)
    if a.task in models.errors:
        p.error(models.errors[a.task])
    out = OUT/"predictions"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    for i,path in enumerate(a.images):
        image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            p.error(f"Unreadable image: {path}")
        result = models.run(a.task,image)
        result["source"] = str(path)
        if a.task=="detect":
            image = draw(image,result["rows"])
        cv2.imencode(".jpg",image)[1].tofile(out/f"{i:03}.jpg")
        save(out/f"{i:03}.json",result)
        print(path,result["counts"],result["rows"][:1])
    print(out)


if __name__=="__main__":
    main()
