"""Spoken obstacle warnings for a visually impaired user.

Called on every analyzed frame with the ranked alerts from PriorityFilter. Decides what
to say, as short phrases such as "chair close ahead" or "person on your left".

Where it is heard (AUDIO_OUT in main.py):
  browser (default): each phrase is sent to the dashboard, and static/speak.js speaks it
                     on the laptop (the board has no speaker). Click "Enable sound" once.
  board:             spoken with espeak-ng on the board's own audio output.

Rules:
  * only "close" and "medium" objects are spoken ("far" ones are not obstacles yet)
  * one entry per class (the most urgent box), so a duplicate box or a box flickering
    between "left" and "ahead" does not cause extra speech
  * a class is not repeated for AUDIO_REPEAT seconds, unless it got closer
    (medium -> close), then it is repeated after AUDIO_COOLDOWN
  * when anything is due, everything in view (up to MAX_ITEMS) is said as one phrase,
    e.g. "person close ahead, bed close ahead", and their timers restart together
  * only one phrase plays at a time. Only NEWS (a new object, or one that came closer)
    may interrupt a less urgent phrase; repeats wait their turn and never cut speech off.
    For the browser this queueing is done in speak.js, using the urgency and the
    "interrupt" flag sent along.
Disable with AUDIO=0.
"""
import logging
import shutil
import subprocess
import threading
import time

from config import Config

logger = logging.getLogger(__name__)

ZONE_WORDS = {"left": "on your left", "center": "ahead", "right": "on your right"}
DIST_RANK = {"far": 0, "medium": 1, "close": 2}
SHORT_NAMES = {"dining table": "table", "potted plant": "plant", "tv": "TV",
               "fire hydrant": "hydrant", "motorcycle": "motorbike"}
MAX_ITEMS = 2        # objects per phrase, most urgent first
PENDING_TTL = 1.5    # a waiting phrase older than this is dropped (out of date)
GONE_AFTER = 4.0     # s; an object unseen this long after its repeat time is "new" again


class AudioAnnouncer:
    def __init__(self, enabled=True, sink=None):
        """sink: callable(text, urgency) that delivers a phrase (e.g. to the browser).
        Without a sink, phrases are spoken locally with espeak-ng."""
        cfg = Config()
        self.sink = sink
        self.cmd = None if sink else (shutil.which("espeak-ng") or shutil.which("espeak"))
        self.enabled = bool(enabled and (sink or self.cmd))
        self.rate = int(cfg.TTS_RATE)
        self.amp = int(max(0.0, min(cfg.TTS_VOLUME, 1.0)) * 150)
        self.cooldown = cfg.AUDIO_COOLDOWN
        self.repeat = getattr(cfg, "AUDIO_REPEAT", 6.0)
        self.last = {}               # class -> (time announced, distance rank)
        self.proc, self.cur_urg = None, 0.0
        self.pending = None          # (text, urgency, time)
        self.lock = threading.Lock()
        if enabled and not self.enabled:
            logger.warning("Audio disabled: espeak-ng not found")
        elif self.enabled and sink:
            logger.info("Audio on: phrases sent to the dashboard browser")
        elif self.enabled:
            logger.info("Audio on (%s, rate=%d, amplitude=%d)", self.cmd, self.rate, self.amp)

    @staticmethod
    def phrase(det):
        name = SHORT_NAMES.get(det["class_name"], det["class_name"])
        where = ZONE_WORDS.get(det.get("zone"), "ahead")
        return f"{name} close {where}" if det.get("distance") == "close" else f"{name} {where}"

    def announce(self, alerts):
        """Call once per analyzed frame (also with an empty list) with ranked alerts."""
        if not self.enabled:
            return
        now = time.time()
        # One entry per class (the most urgent one): a second, smaller box of the same
        # class and a box hovering on a zone boundary must not each trigger speech.
        cur = {}
        for d in alerts:  # already sorted by urgency, highest first
            rank = DIST_RANK.get(d.get("distance"), 0)
            if rank and d["class_name"] not in cur:
                cur[d["class_name"]] = (d, rank)
        news, due = False, False
        for name, (d, rank) in cur.items():
            prev = self.last.get(name)
            if prev is None or now - prev[0] >= self.repeat:
                if prev is None or now - prev[0] >= self.repeat + GONE_AFTER:
                    news = True          # not heard about recently: new object
                due = True
            elif rank > prev[1] and now - prev[0] >= self.cooldown:
                news = due = True        # came closer
        if not due:
            return
        # Say everything currently in view in ONE phrase and restart all their timers
        # together, so e.g. "person" and "bed" are not announced 0.5 s apart and do not
        # cut each other off.
        top = list(cur.values())[:MAX_ITEMS]
        for d, rank in top:
            self.last[d["class_name"]] = (now, rank)
        text = ", ".join(self.phrase(d) for d, _ in top)
        urg = max(float(d.get("urgency_score", 0)) for d, _ in top)
        if self.sink:
            try:
                self.sink(text, urg, news)
                logger.info("SAY%s: %s", "" if news else " (repeat)", text)
            except Exception as e:
                logger.warning("Audio send failed: %s", e)
            return
        with self.lock:
            self._queue(text, urg if news else 0.0, now)
            self._pump(now)

    def _queue(self, text, urg, now):
        busy = self.proc is not None and self.proc.poll() is None
        if busy and urg > self.cur_urg:
            self.proc.terminate()    # more urgent: cut the current phrase short
            try:
                self.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        # never let a less urgent phrase replace a more urgent one that is still waiting
        p = self.pending
        if p is None or urg >= p[1] or now - p[2] > PENDING_TTL:
            self.pending = (text, urg, now)

    def _pump(self, now):
        if self.pending is None:
            return
        if self.proc is not None and self.proc.poll() is None:
            return
        text, urg, t = self.pending
        self.pending = None
        if now - t > PENDING_TTL:
            return
        try:
            self.proc = subprocess.Popen([self.cmd, "-s", str(self.rate), "-a", str(self.amp), text],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.cur_urg = urg
            logger.info("SAY: %s", text)
        except OSError as e:
            logger.warning("Audio failed (%s), disabling", e)
            self.enabled = False
