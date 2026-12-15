#!/usr/bin/env python3
"""STUDENT: train the small YOLOv8n on the teacher's labels.

Starts from COCO-pretrained yolov8n.pt (the same model the board runs today) and
trains it at the board's input size (Config.MODEL_INPUT_SIZE = 320), so what it
learns matches how it is used on the board.

Usage:
    python3 student/train_student.py [--data data/distill/data.yaml]
                                     [--epochs 60] [--device 0]
Then:
    python3 student/export_student.py runs/student/weights/best.pt
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import Config  # noqa: E402


def check_coco_names(yaml_path):
    """detector.py looks class ids up in Config.COCO_CLASSES and expects 84 outputs,
    so the student's classes must be exactly the 80 COCO classes in COCO order."""
    import yaml
    with open(yaml_path) as f:
        names = yaml.safe_load(f).get("names", [])
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    if names != Config.COCO_CLASSES:
        sys.exit(f"{yaml_path}: class list is not the 80 COCO classes in COCO order.\n"
                 f"A student trained on it would not work with detector.py. "
                 f"Build the dataset with teacher/label_frames.py.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(Config.DISTILL_DIR, "data.yaml"))
    ap.add_argument("--model", default=Config.DISTILL_STUDENT_BASE)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=Config.MODEL_INPUT_SIZE)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps")
    a = ap.parse_args()

    if not os.path.exists(a.data):
        sys.exit(f"{a.data} not found. Run teacher/label_frames.py first.")
    check_coco_names(a.data)

    from ultralytics import YOLO
    model = YOLO(a.model)
    kw = dict(data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz,
              project=Config.RUNS_DIR, name="student")
    if a.device is not None:
        kw["device"] = a.device
    model.train(**kw)
    print("Student weights:", model.trainer.best)
    print("Next: python3 student/export_student.py", model.trainer.best)


if __name__ == "__main__":
    main()
