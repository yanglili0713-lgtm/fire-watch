"""Exercise the real Uvicorn startup/shutdown path without connecting a network client."""
import asyncio
from pathlib import Path
import sys
import threading
from uuid import uuid4
import os
import uvicorn
from offline_loop import make_loop

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["FIREWATCH_PORT"] = "8766"
os.environ["FIREWATCH_DATA"] = str(ROOT/"04_outputs/v11/server_checks"/uuid4().hex)


async def check():
    server = uvicorn.Server(uvicorn.Config("firewatch.app:app",host="127.0.0.1",port=8766))
    task = asyncio.create_task(server.serve())
    while not server.started and not task.done():
        await asyncio.sleep(.05)
    if not server.started:
        await task
        raise RuntimeError("Uvicorn startup failed")
    from firewatch.app import app
    try:
        print("Loaded",app.state.models.sources)
        assert not app.state.models.errors
    finally:
        server.should_exit = True
        await task


def launch():
    loop = make_loop()
    try:
        loop.run_until_complete(check())
        result.append(True)
    finally:
        loop.close()


if __name__=="__main__":
    result = []
    t = threading.Thread(target=launch)
    t.start()
    t.join()
    assert result==[True]

