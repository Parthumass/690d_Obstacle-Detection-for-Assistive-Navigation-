"""TEACHER model: the accurate but expensive detector.

YOLOv8n ONNX (detector.ObstacleDetector), ~220 ms per frame on the board. In cascade
mode (CASCADE=1) it does NOT run on every frame: the student (student_model.py) runs
every frame and only calls the teacher when it can't handle the frame itself. Each
teacher result is handed back to the student with StudentModel.learn().
"""
import logging
import time

from detector import ObstacleDetector

logger = logging.getLogger(__name__)


class TeacherModel:
    def __init__(self, detector=None):
        # Reuse the pipeline's detector if given, so the ONNX model is only loaded once.
        self.detector = detector or ObstacleDetector()
        self.runs = 0
        self.total_ms = 0.0

    def detect(self, frame):
        t = time.time()
        dets = self.detector.detect(frame)
        self.runs += 1
        self.total_ms += (time.time() - t) * 1000
        return dets

    @property
    def avg_ms(self):
        return self.total_ms / self.runs if self.runs else 0.0
