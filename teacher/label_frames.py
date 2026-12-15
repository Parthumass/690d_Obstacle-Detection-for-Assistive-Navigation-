#!/usr/bin/env python3
"""TEACHER: label recorded doorbell frames to build the student's training set.

The teacher (a big YOLOv8, run on a PC/GPU) predicts boxes on frames recorded with
record.py / session.sh, and its predictions are saved as YOLO labels. The student is
then trained on these labels (pseudo-label knowledge distillation).

Class ids are always written as COCO indices (Config.COCO_CLASSES), mapped by name, so
the trained student keeps the same 80-class output that detector.py expects.

Usage:
    python3 teacher/label_frames.py data/still data/busy data/pan
            [--teacher yolov8m.pt] [--out data/distill] [--val-frac 0.15] [--overwrite]
Output:
    data/distill/images/{train,val}/*.jpg
    data/distill/labels/{train,val}/*.txt
    data/distill/data.yaml
"""
import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import Config  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
COCO_INDEX = {n: i for i, n in enumerate(Config.COCO_CLASSES)}


def list_images(d):
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


def split(files, val_frac):
    # Consecutive frames are nearly identical, so hold out the END of each recording
    # rather than random frames; otherwise val would leak into train.
    n_val = int(round(len(files) * val_frac))
    if len(files) >= 2 and val_frac > 0:
        n_val = max(n_val, 1)
    cut = len(files) - n_val
    return files[:cut], files[cut:]


def write_yaml(out):
    lines = [f"path: {os.path.abspath(out)}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(Config.COCO_CLASSES)]
    path = os.path.join(out, "data.yaml")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="folders of recorded frames (e.g. data/still)")
    ap.add_argument("--teacher", default=Config.DISTILL_TEACHER_WEIGHTS)
    ap.add_argument("--out", default=Config.DISTILL_DIR)
    ap.add_argument("--imgsz", type=int, default=Config.DISTILL_TEACHER_IMGSZ)
    ap.add_argument("--conf", type=float, default=Config.DISTILL_TEACHER_CONF)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    ap.add_argument("--drop", action="append", default=[],
                    help="class the teacher gets wrong on these recordings; its boxes are not "
                         "written (e.g. --drop refrigerator: yolov8m calls white closet walls fridges)")
    a = ap.parse_args()
    bad = [n for n in a.drop if n not in COCO_INDEX]
    if bad:
        sys.exit(f"--drop: not COCO classes: {bad}")

    if os.path.isdir(a.out) and os.listdir(a.out):
        if not a.overwrite:
            sys.exit(f"{a.out} already exists; pass --overwrite to replace it.")
        shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", s), exist_ok=True)

    from ultralytics import YOLO
    teacher = YOLO(a.teacher)
    dropped = sorted({n for n in teacher.names.values() if n not in COCO_INDEX})
    if dropped:
        print("WARNING: teacher classes not in COCO, ignored:", dropped)

    kw = dict(imgsz=a.imgsz, conf=a.conf, verbose=False)
    if a.device is not None:
        kw["device"] = a.device

    counts, n_img = Counter(), Counter()
    for d in a.dirs:
        files = list_images(d)
        if not files:
            print(f"skip {d}: no images")
            continue
        tag = os.path.normpath(d).strip(os.sep).replace(os.sep, "_")
        for subset, part in zip(("train", "val"), split(files, a.val_frac)):
            for i, p in enumerate(part):
                stem = f"{tag}_{os.path.splitext(os.path.basename(p))[0]}"
                ext = os.path.splitext(p)[1].lower()
                shutil.copy2(p, os.path.join(a.out, "images", subset, stem + ext))
                r = teacher.predict(p, **kw)[0]
                rows = []
                for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
                    name = teacher.names[int(c)]
                    if name in a.drop:
                        counts["(dropped) " + name] += 1
                    elif name in COCO_INDEX:
                        rows.append(f"{COCO_INDEX[name]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                        counts[name] += 1
                # An empty label file = background frame, which is useful training data.
                with open(os.path.join(a.out, "labels", subset, stem + ".txt"), "w") as f:
                    f.write("\n".join(rows) + ("\n" if rows else ""))
                n_img[subset] += 1
                if i % 100 == 0:
                    print(f"{d} [{subset}] {i}/{len(part)}", flush=True)

    if not n_img["train"]:
        sys.exit("No images were labeled.")
    y = write_yaml(a.out)
    print(f"\nLabeled {n_img['train']} train / {n_img['val']} val images -> {y}")
    for name, c in counts.most_common():
        print(f"  {name:<15} {c}")


if __name__ == "__main__":
    main()
