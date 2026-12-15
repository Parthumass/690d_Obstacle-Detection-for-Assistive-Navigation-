import cv2, time, logging
from detector import ObstacleDetector
from distance_Estimator import DistanceEstimator
from spatial_Zone import SpatialZoneClassifier
from priority_filter import PriorityFilter
from config import Config

logger = logging.getLogger(__name__)
FONT = cv2.FONT_HERSHEY_SIMPLEX
SRC_COLOR = {"teacher": (0, 255, 0), "student": (0, 165, 255)}
DIST_COLOR = {"close": (0, 0, 255), "medium": (0, 200, 255), "far": (0, 255, 0)}


class InferencePipeline:
    """analyze() runs the model, draw() paints boxes. Split so they can run at different rates."""

    def __init__(self, use_tensorrt=None):
        cfg = Config()
        self.detector = ObstacleDetector(use_tensorrt=use_tensorrt)
        self.distance = DistanceEstimator()
        self.zone = SpatialZoneClassifier(frame_width=cfg.FRAME_WIDTH)
        self.priority = PriorityFilter()
        self.det_fps, self._dc, self._dt = 0.0, 0, time.time()
        logger.info("InferencePipeline ready.")

    def analyze(self, frame):
        return self.enrich(self.detector.detect(frame))

    def enrich(self, raw):
        """Distance/zone/priority on already-made detections (teacher or student)."""
        enriched = self.zone.enrich(self.distance.enrich(raw))
        alerts = self.priority.filter_and_rank(enriched)
        self._dc += 1
        el = time.time() - self._dt
        if el >= 1.0:
            self.det_fps, self._dc, self._dt = self._dc / el, 0, time.time()
        return enriched, alerts

    def draw(self, frame, dets, stream_fps=0.0, cascade=None):
        out = frame.copy()
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            # cascade mode: green = teacher (YOLO) box, orange = student (tracked) box
            src = d.get("src")
            col = SRC_COLOR.get(src, (0, 255, 0))
            tag = {"teacher": " [T]", "student": " [S]"}.get(src, "")
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            cv2.putText(out, f"{d['class_name']} {d['confidence']:.2f}{tag}",
                        (x1, max(y1 - 6, 12)), FONT, 0.5, col, 1, cv2.LINE_AA)
            c = DIST_COLOR.get(d["distance"], (255, 255, 255))
            cv2.putText(out, f"{d['distance']} | {d['zone']}", (x1, y2 + 18),
                        FONT, 0.45, c, 1, cv2.LINE_AA)
        cv2.putText(out, f"cam {stream_fps:.0f} fps | det {self.det_fps:.1f}/s",
                    (10, 30), FONT, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        if cascade:
            cv2.putText(out, f"teacher {cascade['t_rate']:.1f}/s | student {cascade['s_rate']:.1f}/s"
                             f" | YOLO skipped {cascade['skip']:.0f}%",
                        (10, 58), FONT, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return out
