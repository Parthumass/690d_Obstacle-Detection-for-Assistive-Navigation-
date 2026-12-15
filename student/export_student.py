#!/usr/bin/env python3
"""STUDENT: export trained student weights to ONNX for the board, and check that
detector.py can use the result.

By default this writes models/yolov8n_distilled.onnx and does NOT replace the
model the board currently runs (models/yolov8n.onnx). Try it on the board with:
    MODEL_ONNX=models/yolov8n_distilled.onnx python3 main.py

Usage:
    python3 student/export_student.py runs/student/weights/best.pt
            [--out models/yolov8n_distilled.onnx] [--imgsz 320]
"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import Config  # noqa: E402


def output_shape(path, imgsz):
    import numpy as np
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0]
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    return list(inp.shape), s.run(None, {inp.name: x})[0].shape


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="student .pt from train_student.py")
    ap.add_argument("--out", default=Config.DISTILL_STUDENT_ONNX)
    ap.add_argument("--imgsz", type=int, default=Config.MODEL_INPUT_SIZE)
    ap.add_argument("--force", action="store_true", help="allow overwriting the model the board runs now")
    a = ap.parse_args()

    live = os.path.abspath(Config.ONNX_PATH)
    if os.path.abspath(a.out) == live and not a.force:
        sys.exit(f"Refusing to overwrite the live model {live}. Use a different --out, or --force.")
    if a.imgsz != Config.MODEL_INPUT_SIZE:
        print(f"NOTE: exporting at {a.imgsz} but config MODEL_INPUT_SIZE is {Config.MODEL_INPUT_SIZE}; "
              f"change MODEL_INPUT_SIZE to match before deploying.")

    from ultralytics import YOLO
    # Same settings as the current board model: static shape, no NMS in the graph
    # (detector.py does NMS), opset 12 so OpenCV DNN can also load it.
    onnx = YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True,
                                  dynamic=False, nms=False)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    shutil.copy2(onnx, a.out)
    print("Exported ->", a.out)

    # Compatibility checks against what detector.py expects: (1, 84, N).
    in_shape, out_shape = output_shape(a.out, a.imgsz)
    print("input", in_shape, "output", out_shape)
    ok = len(out_shape) == 3 and out_shape[0] == 1 and out_shape[1] == 4 + len(Config.COCO_CLASSES)
    if os.path.exists(Config.ONNX_PATH) and a.imgsz == Config.MODEL_INPUT_SIZE:
        _, live_shape = output_shape(Config.ONNX_PATH, a.imgsz)
        print("current board model output", live_shape)
        ok = ok and tuple(live_shape) == tuple(out_shape)
    try:
        import cv2
        cv2.dnn.readNetFromONNX(a.out)
        print("OpenCV DNN loads it: yes")
    except Exception as e:  # board falls back to OpenCV DNN if onnxruntime is missing
        print("OpenCV DNN load check skipped/failed:", e)
    if not ok:
        sys.exit("FAILED: output shape does not match what detector.py expects. Do not deploy.")
    print("OK: drop-in compatible with detector.py.")


if __name__ == "__main__":
    main()
