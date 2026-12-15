import cv2, glob, json, os, sys
import numpy as np
from config import Config
from utils import resize_keep_aspect

d = sys.argv[1] if len(sys.argv) > 1 else "data/still"
files = sorted(glob.glob(d + "/*.jpg"))
cfg = Config()
ts, gs = [], []
need = not os.path.exists(d + "/gt.json")
gt = [] if need else json.load(open(d + "/gt.json"))
if need:
    from inference_pipeline import InferencePipeline
    pipe = InferencePipeline()
for i, p in enumerate(files):
    ts.append(int(os.path.basename(p).split("_")[1].split(".")[0]) / 1000.0)
    fr = resize_keep_aspect(cv2.imread(p), cfg.FRAME_WIDTH)
    gs.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 48)).astype("float32"))
    if need:
        dets, _ = pipe.analyze(fr)
        gt.append([{"c": x["class_name"], "b": [float(v) for v in x["bbox"]]} for x in dets])
        if i % 100 == 0:
            print("model", i, "/", len(files), flush=True)
if need:
    json.dump(gt, open(d + "/gt.json", "w"))

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0

def sim(thr, max_age=1.0):
    ref, t_run, cur = None, -1e9, []
    ran = tot = m_cls = m_box = 0
    worst, start = 0.0, None
    for i in range(len(gs)):
        if ref is None or ts[i] - t_run >= max_age or float(abs(gs[i] - ref).mean()) >= thr:
            ref, t_run, cur = gs[i], ts[i], gt[i]
            ran += 1
        miss = False
        for o in gt[i]:
            tot += 1
            same = [c for c in cur if c["c"] == o["c"]]
            if same:
                m_cls += 1
            else:
                miss = True
            if any(iou(c["b"], o["b"]) >= 0.5 for c in same):
                m_box += 1
        if miss and start is None:
            start = ts[i]
        if not miss and start is not None:
            worst, start = max(worst, ts[i] - start), None
    if start is not None:
        worst = max(worst, ts[-1] - start)
    n = max(len(gs), 1)
    return 100.0 * ran / n, 100.0 * m_cls / max(tot, 1), 100.0 * m_box / max(tot, 1), worst

print(f"{d}: {len(gs)} frames, {ts[-1] - ts[0]:.0f} s, {sum(len(x) for x in gt)} detections")
print("thr   model_runs  class_recall  box_recall  worst_miss_s")
for thr in [0, 2, 4, 6, 8, 10, 12, 16, 20]:
    r = sim(thr)
    print(f"{thr:<5} {r[0]:>8.0f}%  {r[1]:>10.1f}%  {r[2]:>9.1f}%  {r[3]:>11.1f}")
