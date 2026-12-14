"""CSRT (OpenCV-contrib) as a line-protocol worker, run with .venv_cv because the VLM environment's
OpenCV has no legacy trackers. Frames are read from a directory ({k:05d}{ext}; PNG in patch mode, so that the
patch engine sees the decoded frames, JPEG when bridging the frames of the SAM 2.1 path).
stdin:  {"cmd":"init","dir":...,"k":0,"box":[x,y,w,h],"ext":".png"} | {"cmd":"update","k":5} | {"cmd":"quit"}
stdout: {"box":[x,y,w,h]} or {"box":null}"""
import json
import os
import sys

import cv2

trk, d, ext = None, None, ".jpg"
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req["cmd"] == "quit":
        break
    if req["cmd"] == "init":
        d, ext = req["dir"], req.get("ext", ".jpg")
        im = cv2.imread(os.path.join(d, f"{req['k']:05d}{ext}"))
        x, y, w, h = req["box"]
        trk = cv2.TrackerCSRT_create()
        trk.init(im, (int(round(x)), int(round(y)), max(2, int(round(w))), max(2, int(round(h)))))
        print(json.dumps({"box": [x, y, w, h]}), flush=True)
    elif req["cmd"] == "update":
        im = cv2.imread(os.path.join(d, f"{req['k']:05d}{ext}"))
        ok, b = trk.update(im)
        print(json.dumps({"box": [float(v) for v in b] if ok and b[2] > 0 and b[3] > 0 else None}), flush=True)
