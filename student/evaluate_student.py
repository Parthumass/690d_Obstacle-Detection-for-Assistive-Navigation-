#!/usr/bin/env python3
"""STUDENT: compare students against the teacher on recorded frames.

Runs the teacher as the reference, then runs each student ONNX through the real
board detector (detector.ObstacleDetector, same preprocessing, thresholds and NMS)
and reports how well each one agrees with the teacher. Use it to decide whether a
new student is better than the one on the board before deploying it.

Usage (on a PC with ultralytics + onnxruntime + opencv):
    python3 student/evaluate_student.py data/busy [data/pan ...]
            [--student models/yolov8n_distilled.onnx] [--teacher yolov8m.pt]
"""
import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import Config  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def frames(dirs):
    import cv2
    from utils import resize_keep_aspect
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            if p.lower().endswith(IMG_EXT):
                img = cv2.imread(p)
                if img is not None:
                    yield resize_keep_aspect(img, Config.FRAME_WIDTH)   # same as main.py


def match(ref, hyp, thr=0.5):
    """Greedy same-class IoU matching. Returns number of matched pairs."""
    from utils import compute_iou
    used, m = set(), 0
    for r in ref:
        best, bj = thr, None
        for j, h in enumerate(hyp):
            if j in used or h["c"] != r["c"]:
                continue
            iou = compute_iou(r["b"], h["b"])
            if iou >= best:
                best, bj = iou, j
        if bj is not None:
            used.add(bj)
            m += 1
    return m


def run_student(path, imgs):
    from detector import ObstacleDetector
    saved = Config.ONNX_PATH
    Config.ONNX_PATH = path
    try:
        det = ObstacleDetector()
    finally:
        Config.ONNX_PATH = saved
    out, t = [], 0.0
    for f in imgs:
        t0 = time.time()
        ds = det.detect(f)
        t += time.time() - t0
        out.append([{"c": d["class_name"], "b": d["bbox"]} for d in ds if d["class_name"] in Config.OBSTACLE_PRIORITY])
    return out, t / max(len(imgs), 1) * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--teacher", default=Config.DISTILL_TEACHER_WEIGHTS)
    ap.add_argument("--student", action="append", default=None,
                    help="student ONNX to test (repeatable). Default: board model + new student")
    ap.add_argument("--drop", action="append", default=[],
                    help="class the teacher is wrong about (same as label_frames.py --drop); "
                         "removed from the reference, and student boxes of it count as false alarms")
    a = ap.parse_args()

    students = a.student or [Config.ONNX_PATH, Config.DISTILL_STUDENT_ONNX]
    students = [s for s in students if os.path.exists(s) or print("missing, skipped:", s)]
    imgs = list(frames(a.dirs))
    if not imgs or not students:
        sys.exit("Need frames and at least one student ONNX.")

    from ultralytics import YOLO
    teacher = YOLO(a.teacher)
    ref = []
    for f in imgs:
        r = teacher.predict(f, imgsz=Config.DISTILL_TEACHER_IMGSZ, conf=Config.CONFIDENCE_THRESHOLD, verbose=False)[0]
        ref.append([{"c": teacher.names[int(c)], "b": tuple(int(v) for v in b)}
                    for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())
                    if teacher.names[int(c)] in Config.OBSTACLE_PRIORITY
                    and teacher.names[int(c)] not in a.drop])
    n_ref = sum(map(len, ref))
    print(f"{len(imgs)} frames, teacher found {n_ref} objects\n")
    print(f"{'student':<40} {'recall':>7} {'precision':>9} {'ms/frame':>9}")
    for s in students:
        hyp, ms = run_student(s, imgs)
        m = sum(match(r, h) for r, h in zip(ref, hyp))
        n_hyp = sum(map(len, hyp))
        print(f"{os.path.relpath(s, ROOT):<40} {100 * m / max(n_ref, 1):>6.1f}% "
              f"{100 * m / max(n_hyp, 1):>8.1f}% {ms:>9.0f}")
    print("\nrecall/precision are measured against the teacher, not hand labels.")


if __name__ == "__main__":
    main()
