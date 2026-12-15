#!/usr/bin/env python3
"""TEACHER: fine-tune a large YOLOv8 (default yolov8m.pt) on a labeled dataset.

Runs on a PC/GPU, never on the board. This step is OPTIONAL: the COCO-pretrained
yolov8m.pt already works as a teacher, so you can go straight to label_frames.py.

Usage:
    python3 teacher/train_teacher.py [--data data/indoor_obstacles/data.yaml]
                                     [--model yolov8m.pt] [--epochs 50] [--device 0]
Then use the result with:
    python3 teacher/label_frames.py --teacher runs/teacher/weights/best.pt ...
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import Config  # noqa: E402


def dataset_names(yaml_path):
    import yaml
    with open(yaml_path) as f:
        names = yaml.safe_load(f).get("names", [])
    return list(names.values()) if isinstance(names, dict) else list(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=Config.FINETUNE_DATA_YAML)
    ap.add_argument("--model", default="yolov8m.pt", help="teacher starting weights (yolov8s/m/l/x.pt)")
    ap.add_argument("--epochs", type=int, default=Config.FINETUNE_EPOCHS)
    ap.add_argument("--batch", type=int, default=Config.FINETUNE_BATCH)
    ap.add_argument("--imgsz", type=int, default=Config.FINETUNE_IMGSZ)
    ap.add_argument("--lr", type=float, default=Config.FINETUNE_LR)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps")
    a = ap.parse_args()

    if not os.path.exists(a.data):
        sys.exit(f"Dataset yaml not found: {a.data}\n"
                 f"Nothing to fine-tune on. The COCO-pretrained {a.model} works as a teacher "
                 f"as-is, so skip this step and run teacher/label_frames.py.")

    # The student must keep the 80 COCO classes (detector.py indexes Config.COCO_CLASSES),
    # so teacher classes are mapped to COCO by name when labeling. Warn about any that can't be.
    unknown = [n for n in dataset_names(a.data) if n not in Config.COCO_CLASSES]
    if unknown:
        print(f"WARNING: these classes are not COCO names and will be dropped when the "
              f"teacher labels data for the student: {unknown}")

    from ultralytics import YOLO
    model = YOLO(a.model)
    kw = dict(data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, lr0=a.lr,
              project=Config.RUNS_DIR, name="teacher")
    if a.device is not None:
        kw["device"] = a.device
    model.train(**kw)
    print("Teacher weights:", model.trainer.best)


if __name__ == "__main__":
    main()
