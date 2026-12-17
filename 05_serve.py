import argparse
import os

import uvicorn


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    args = parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error("Invalid port")
    os.environ["FIREWATCH_PORT"] = str(args.port)
    uvicorn.run("firewatch.app:app",host="127.0.0.1",port=args.port)
