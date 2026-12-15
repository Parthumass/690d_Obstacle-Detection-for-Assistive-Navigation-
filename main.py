#!/usr/bin/env python3
"""Offline Smart Doorbell. Usage: python3 main.py [source]"""
import cv2, sys, time, signal, logging, threading
from config import Config
from inference_pipeline import InferencePipeline
from flash_server import DashboardServer
from utils import save_snapshot, resize_keep_aspect, log_detection

STREAM_FPS = 20

Config.ensure_dirs()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(Config.LOG_FILE), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main")


def open_source(src):
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    if isinstance(src, int) or str(src).startswith("/dev/video") or str(src).startswith("/dev/v4l"):
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap, True
    return cv2.VideoCapture(src), False


class Grabber:
    """Reads the source in a thread and always keeps the newest frame."""
    def __init__(self, cap, source, live):
        self.cap, self.source, self.live = cap, source, live
        self.frame, self.seq, self.ok, self.running = None, 0, True, True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        fails = 0
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if not self.live:
                    self.cap.release()
                    self.cap, _ = open_source(self.source)
                    time.sleep(0.2)
                    continue
                fails += 1
                if fails > 30:
                    self.ok = False
                    return
                time.sleep(0.05)
                continue
            fails = 0
            with self.lock:
                self.frame, self.seq = f, self.seq + 1
            if not self.live:
                time.sleep(1 / 15)

    def get(self):
        with self.lock:
            return self.frame, self.seq


class DoorbellSystem:
    def __init__(self, source):
        self.cfg = Config()
        self.source = source
        self.running = False
        logger.info("=== Offline Smart Doorbell | source=%s ===", source)
        cap, live = open_source(source)
        if not cap.isOpened():
            logger.critical("Cannot open source %s", source)
            sys.exit(1)
        self.grab = Grabber(cap, source, live)
        self.pipeline = InferencePipeline()
        self.dashboard = DashboardServer()
        self._dets, self._lock = [], threading.Lock()
        self._last_evt, self._lat, self._sfps = 0.0, [], 0.0
        self._cstats = None  # teacher/student rates for the overlay (cascade mode only)
        import os as _os
        from audio_alerts import AudioAnnouncer
        # AUDIO_OUT=browser (default): phrases go to the dashboard and the laptop speaks them.
        # AUDIO_OUT=board: spoken on the board's own audio output with espeak-ng.
        sink = None
        if _os.environ.get("AUDIO_OUT", "browser") == "browser":
            sink = lambda text, urg, intr: self.dashboard.sio.emit(
                "speak", {"text": text, "urgency": urg, "interrupt": intr})
        self.speaker = AudioAnnouncer(enabled=_os.environ.get("AUDIO", "1") == "1", sink=sink)
        signal.signal(signal.SIGINT, self._stop)
        signal.signal(signal.SIGTERM, self._stop)

    def _stop(self, *_):
        self.running = False

    def _det_loop(self):
        last, n = -1, 0
        import os as _os
        gate_on = _os.environ.get("GATE", "1") == "1"
        thr = float(_os.environ.get("GATE_THR", "6.0"))
        max_age = float(_os.environ.get("GATE_MAX_AGE", "1.0"))
        ref, t_run, ran, skipped = None, 0.0, 0, 0
        t_rep, cpu_rep = time.time(), time.process_time()
        # CASCADE=1: student (student_model.py) runs every frame, teacher (teacher_model.py,
        # the YOLO) only when the student asks. Replaces the GATE logic while on.
        cascade = _os.environ.get("CASCADE", "0") == "1"
        if cascade:
            from student_model import StudentModel
            from teacher_model import TeacherModel
            teacher = TeacherModel(self.pipeline.detector)
            student = StudentModel(new_thr=float(_os.environ.get("STUDENT_THR", "6.0")),
                                   max_age=float(_os.environ.get("STUDENT_MAX_AGE", "1.0")))
            logger.info("CASCADE on: student every frame, teacher on demand (thr=%.1f max_age=%.1fs)",
                        student.new_thr, student.max_age)
            win_t, win_T, win_S = time.time(), 0, 0
        while self.running:
            f, seq = self.grab.get()
            if f is None or seq == last:
                time.sleep(0.005)
                continue
            last = seq
            frame = resize_keep_aspect(f, self.cfg.FRAME_WIDTH)
            now = time.time()
            if now - t_rep >= 5:
                el = now - t_rep
                logger.info("GATE on=%s cascade=%s thr=%.1f ran=%d skipped=%d skip=%.0f%% run_rate=%.1f/s cpu=%.0f%%(of 400)",
                            gate_on, int(cascade), thr, ran, skipped, 100.0 * skipped / max(ran + skipped, 1),
                            ran / el, 100.0 * (time.process_time() - cpu_rep) / el)
                ran = skipped = 0
                t_rep, cpu_rep = now, time.process_time()
            if cascade:
                t0 = time.time()
                raw = student.predict(frame)
                if raw is None:                      # student unsure -> teacher (YOLO)
                    raw = teacher.detect(frame)
                    student.learn(frame, raw)
                    src = "teacher"
                    ran += 1
                    win_T += 1
                else:                                # student handled it, YOLO skipped
                    src = "student"
                    skipped += 1
                    win_S += 1
                for d in raw:
                    d["src"] = src
                dets, alerts = self.pipeline.enrich(raw)
                if now - win_t >= 2.0:
                    el = now - win_t
                    self._cstats = {"t_rate": win_T / el, "s_rate": win_S / el,
                                    "skip": 100.0 * win_S / max(win_T + win_S, 1)}
                    win_t, win_T, win_S = now, 0, 0
            else:
                if gate_on:
                    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48)).astype("float32")
                    if ref is not None and now - t_run < max_age and float(abs(g - ref).mean()) < thr:
                        skipped += 1
                        continue
                    ref = g
                t_run = now
                ran += 1
                t0 = time.time()
                dets, alerts = self.pipeline.analyze(frame)
            self.speaker.announce(alerts)   # spoken warnings, every analyzed frame
            lat = (time.time() - t0) * 1000
            with self._lock:
                self._dets = dets
            self._lat.append(lat)
            n += 1
            if n % 20 == 0:
                logger.info("det=%d avg_latency=%.0f ms det_fps=%.1f cam_fps=%.0f",
                            n, sum(self._lat[-20:]) / 20, self.pipeline.det_fps, self._sfps)
            if alerts and time.time() - self._last_evt > self.cfg.DOORBELL_EVENT_COOLDOWN:
                self._last_evt = time.time()
                shot = self.pipeline.draw(frame, dets, self._sfps, self._cstats)
                path = save_snapshot(shot, alerts)
                logger.info("DOORBELL EVENT (%.0f ms): %s -> %s", lat,
                            "; ".join(log_detection(a) for a in alerts), path)
                self.dashboard.broadcast(alerts)

    def run(self):
        self.dashboard.run_background()
        time.sleep(1)
        self.running = True
        logger.info("Dashboard -> http://<board-ip>:%d", self.cfg.FLASK_PORT)
        threading.Thread(target=self._det_loop, daemon=True).start()
        period, seen, cnt, t_fps = 1.0 / STREAM_FPS, -1, 0, time.time()
        while self.running and self.grab.ok:
            t0 = time.time()
            f, seq = self.grab.get()
            if f is None or seq == seen:
                time.sleep(0.004)
                continue
            seen = seq
            frame = resize_keep_aspect(f, self.cfg.FRAME_WIDTH)
            with self._lock:
                dets = self._dets
            self.dashboard.update_frame(self.pipeline.draw(frame, dets, self._sfps, self._cstats))
            cnt += 1
            el = time.time() - t_fps
            if el >= 1.0:
                self._sfps, cnt, t_fps = cnt / el, 0, time.time()
            wait = period - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
        if not self.grab.ok:
            logger.error("Camera failing, stopping.")
        self.grab.running = False
        self.running = False
        time.sleep(0.3)
        self.grab.cap.release()
        logger.info("Stopped.")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else Config.CAMERA_SOURCE
    DoorbellSystem(src).run()
