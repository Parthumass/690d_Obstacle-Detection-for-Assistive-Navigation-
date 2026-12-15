"""STUDENT model: a cheap per-frame detector that learns from the teacher.

Runs on every frame in a few ms, with no neural network:
  * It takes the teacher's (YOLO's) last boxes and follows each object with sparse
    optical flow (Lucas-Kanade), so boxes keep moving with people between teacher runs.
  * It decides when the teacher is needed. predict() returns None, meaning "ask the
    teacher", when:
      - there is no teacher result yet, or the last one is older than max_age seconds
      - the image changed OUTSIDE the tracked boxes (something new may have appeared)
      - an object can't be tracked any more (too few flow points, or it left the frame)
    Movement of already-known objects is handled by tracking, so it does not cost a
    YOLO run. That is what lets the teacher skip far more frames than the plain
    motion gate (GATE=1) in main.py.

Usage:
    dets = student.predict(frame)
    if dets is None:
        dets = teacher.detect(frame)
        student.learn(frame, dets)
"""
import time

import cv2
import numpy as np

TINY = (64, 48)  # same tiny grayscale size as the motion gate in main.py
MOVED_PX = 6     # a tracked box that shifted less than this (pixels) counts as still


class StudentModel:
    def __init__(self, new_thr=6.0, max_age=1.0, min_points=5, work_width=320):
        self.new_thr = new_thr          # mean abs diff (0-255) outside boxes that triggers the teacher
        self.max_age = max_age          # always ask the teacher at least this often (s)
        self.min_points = min_points    # fewer good flow points than this = object lost
        self.work_width = work_width    # optical flow runs on a downscaled frame
        self.reset()

    def reset(self):
        self.prev = None
        self.ref_tiny = None
        self.tracks = []
        self.t_teacher = -1e9

    # ---------------------------------------------------------------- helpers
    def _gray(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H, W = g.shape[:2]
        s = self.work_width / float(W)
        return cv2.resize(g, (self.work_width, max(int(H * s), 1))), s

    @staticmethod
    def _tiny(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), TINY).astype("float32")

    # ---------------------------------------------------------------- teacher -> student
    def learn(self, frame, dets, now=None):
        """Take the teacher's detections for this frame as the new ground truth."""
        now = time.time() if now is None else now
        gray, s = self._gray(frame)
        self.prev, self.scale = gray, s
        self.ref_tiny = self._tiny(frame)
        self.frame_hw = frame.shape[:2]
        self.t_teacher = now
        self.tracks = []
        for d in dets:
            x1, y1, x2, y2 = [int(round(v * s)) for v in d["bbox"]]
            mask = np.zeros_like(gray)
            # shrink the box a little so points land on the object, not the background
            mx, my = (x2 - x1) // 6, (y2 - y1) // 6
            mask[y1 + my:y2 - my, x1 + mx:x2 - mx] = 255
            pts = cv2.goodFeaturesToTrack(gray, maxCorners=30, qualityLevel=0.01,
                                          minDistance=3, mask=mask)
            self.tracks.append({"det": dict(d), "orig": d["bbox"],
                                "pts": pts if pts is not None else np.empty((0, 1, 2), np.float32)})

    # ---------------------------------------------------------------- per frame
    def predict(self, frame, now=None):
        """Return detections for this frame, or None if the teacher must run."""
        now = time.time() if now is None else now
        if self.prev is None or now - self.t_teacher >= self.max_age:
            return None
        if frame.shape[:2] != self.frame_hw:
            return None

        # 1. New content? Compare with the teacher's frame, ignoring only objects that
        #    MOVED (where they were and where they are now): their change is explained by
        #    tracking. Still objects (a bed, a table) are NOT ignored, so something new
        #    appearing in front of them still calls the teacher.
        H, W = self.frame_hw
        fx, fy = TINY[0] / float(W), TINY[1] / float(H)
        keep = np.ones((TINY[1], TINY[0]), bool)
        for t in self.tracks:
            moved = max(abs(a - b) for a, b in zip(t["orig"], t["det"]["bbox"]))
            if moved < MOVED_PX:
                continue
            for b in (t["orig"], t["det"]["bbox"]):
                x1, y1, x2, y2 = b
                keep[max(int(y1 * fy) - 1, 0):int(y2 * fy) + 2,
                     max(int(x1 * fx) - 1, 0):int(x2 * fx) + 2] = False
        tiny = self._tiny(frame)
        if keep.mean() >= 0.1:  # enough background left to judge
            if float(np.abs(tiny - self.ref_tiny)[keep].mean()) >= self.new_thr:
                return None

        # 2. Move every known object with optical flow.
        gray, s = self._gray(frame)
        out = []
        for t in self.tracks:
            if len(t["pts"]) < self.min_points:
                return None
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, t["pts"], None,
                                                  winSize=(15, 15), maxLevel=2)
            ok = st.reshape(-1) == 1
            if ok.sum() < self.min_points:
                return None
            dx, dy = np.median((nxt[ok] - t["pts"][ok]).reshape(-1, 2), axis=0) / s
            x1, y1, x2, y2 = t["det"]["bbox"]
            nx1, ny1, nx2, ny2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
            cx1, cy1, cx2, cy2 = max(nx1, 0), max(ny1, 0), min(nx2, W), min(ny2, H)
            # object mostly left the frame: let the teacher take a fresh look
            if (cx2 - cx1) * (cy2 - cy1) < 0.5 * (nx2 - nx1) * (ny2 - ny1):
                return None
            t["pts"] = nxt[ok].reshape(-1, 1, 2)
            d = dict(t["det"])
            d["bbox"] = (int(cx1), int(cy1), int(cx2), int(cy2))
            d["bbox_center"] = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)
            d["bbox_area_ratio"] = round(max(cx2 - cx1, 1) * max(cy2 - cy1, 1) / float(H * W), 5)
            t["det"] = d
            out.append(dict(d))  # copy: the pipeline adds keys in place
        self.prev = gray
        return out
