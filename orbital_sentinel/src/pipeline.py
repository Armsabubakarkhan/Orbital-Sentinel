"""
The complete per-frame pipeline, independent of any GUI:

    frame -> rack calibration (ArUco) -> hand / pose tracking
          -> object detection -> hand-object containment
          -> rack-relative hand position -> protocol state machine
          -> voice alert + JSONL log + annotated frame

The GUI and the headless runner both drive this class, so what the
jury sees on screen is exactly what the automated tests exercise.
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import RackCalibrator
from .config import ProtocolConfig
from .motion import MotionHeat
from .object_detector import (Detection, ObjectDetector, check_containment,
                              resolve_tools)
from .pose_backend import DetectionResult, PoseBackend
from .protocol_matcher import HandObs, MatchEvent, ProtocolMatcher, StepStatus
from .structured_logger import StructuredLogger
from .voice_alerts import VoiceAlertEngine

TEAL = (180, 190, 60)      # BGR
BLUE = (192, 112, 0)
AMBER = (61, 163, 232)
GREEN = (93, 163, 61)
RED = (69, 69, 214)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)


@dataclass
class HandView:
    palm_px: Tuple[float, float]
    point_norm: Tuple[float, float]
    tools: List[str]
    source: str


@dataclass
class FrameOutput:
    frame: np.ndarray
    events: List[MatchEvent] = field(default_factory=list)
    hands: List[HandView] = field(default_factory=list)
    detections: List[Detection] = field(default_factory=list)
    calibrated: bool = False
    dwell_progress: float = 0.0
    stats: Dict[str, float] = field(default_factory=dict)
    motion: float = 0.0


class _Ema:
    def __init__(self, alpha=0.15):
        self.v: Optional[float] = None
        self.a = alpha

    def add(self, x: float) -> float:
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


class Pipeline:
    def __init__(self, cfg: ProtocolConfig, backend: PoseBackend, detector: ObjectDetector,
                 calibrator: Optional[RackCalibrator] = None,
                 logger: Optional[StructuredLogger] = None,
                 voice: Optional[VoiceAlertEngine] = None,
                 detect_every: int = 2, calib_every: int = 3,
                 clock: Callable[[], float] = time.monotonic, draw: bool = True,
                 motion: Optional[MotionHeat] = None, show_heat: bool = True):
        self.cfg = cfg
        self.backend = backend
        self.detector = detector
        self.calibrator = calibrator
        self.logger = logger
        self.voice = voice
        self.detect_every = max(1, detect_every)
        self.calib_every = max(1, calib_every)
        self.clock = clock
        self.draw = draw
        self.motion = motion
        self.show_heat = show_heat
        self.tools_verified = detector.name != "none"
        self.matcher = ProtocolMatcher(cfg, require_tools=self.tools_verified)
        self.listeners: List[Callable[[MatchEvent], None]] = []

        self._frame_i = 0
        self._H = None
        self._Hinv = None
        self._H_time = -1e9
        self._dets: List[Detection] = []
        self._dets_time = -1e9
        self._cmds: Deque[str] = deque()
        self._lock = threading.Lock()
        self._ema = {k: _Ema() for k in ("frame", "pose", "detect", "calib")}
        self._last_t: Optional[float] = None
        self.completed_announced = False
        self._t_first: Optional[float] = None
        self.counters = {"frames": 0, "auto_complete": 0, "manual_complete": 0,
                         "errors": 0, "manual_errors": 0}

    # ------------------------------------------------------------ control
    def request(self, command: str):
        """Thread-safe: GUI buttons enqueue commands, the frame loop applies them."""
        with self._lock:
            self._cmds.append(command)

    def reset(self):
        self.matcher.reset()
        self.completed_announced = False
        self._dets = []
        if self.logger:
            self.logger.append(None, None, "sequence reset", "INFO",
                               extra={"mode": "manual", "experiment": self.cfg.experiment_id})

    def announce_start(self):
        if self.voice:
            self.voice.speak(f"{self.cfg.name} ready. First step: {self.matcher.next_prompt()}.")

    def _apply_commands(self, events: List[MatchEvent]):
        with self._lock:
            cmds, self._cmds = list(self._cmds), deque()
        for c in cmds:
            if c == "complete":
                e = self.matcher.force_complete()
                if e:
                    events.append(e); self._handle_event(e)
            elif c == "error":
                e = self.matcher.force_error()
                events.append(e); self._handle_event(e)
            elif c == "reset":
                self.reset(); self.announce_start()

    # -------------------------------------------------------------- frame
    def process(self, frame_bgr: np.ndarray) -> FrameOutput:
        t = self.clock()
        if self._t_first is None:
            self._t_first = t
        h, w = frame_bgr.shape[:2]
        self._frame_i += 1
        self.counters["frames"] += 1
        events: List[MatchEvent] = []
        self._apply_commands(events)

        # rack calibration (reuse the last good homography for up to 2 s if markers are briefly hidden)
        t0 = time.perf_counter()
        if self.calibrator is not None and (self._frame_i % self.calib_every == 1 or self._H is None):
            res = self.calibrator.detect(frame_bgr)
            if res.calibrated:
                self._H, self._Hinv, self._H_time = res.homography, res.inverse_homography, t
        if self._H is not None and t - self._H_time > 2.0:
            self._H = self._Hinv = None
        calibrated = self._H is not None
        calib_ms = self._ema["calib"].add((time.perf_counter() - t0) * 1000)

        # hands / pose
        t0 = time.perf_counter()
        result: DetectionResult = self.backend.process(frame_bgr)
        pose_ms = self._ema["pose"].add((time.perf_counter() - t0) * 1000)

        # objects (every N frames; detections are reused for up to 0.6 s in between)
        detect_ms = self._ema["detect"].v or 0.0
        if self.detector.name != "none":
            if self._frame_i % self.detect_every == 1 or self.detect_every == 1:
                t0 = time.perf_counter()
                raw = self.detector.detect(frame_bgr)
                detect_ms = self._ema["detect"].add((time.perf_counter() - t0) * 1000)
                self._dets = resolve_tools(raw, self.cfg.tool_for_detector_class)
                self._dets_time = t
            elif t - self._dets_time > 0.6:
                self._dets = []

        # hand-object containment + rack-relative position
        views: List[HandView] = []
        obs: List[HandObs] = []
        best_conf: Dict[str, float] = {}
        for hand in result.hands:
            palm = hand.palm
            norm = self._to_norm(palm, w, h)
            held: List[str] = []
            for d in self._dets:
                if check_containment(d.bbox, hand.points, self.cfg.containment_min_points):
                    if d.tool not in held:
                        held.append(d.tool)
                    best_conf[d.tool] = max(best_conf.get(d.tool, 0.0), d.confidence)
            views.append(HandView(palm, norm, held, hand.source))
            obs.append(HandObs(norm, frozenset(held), hand.source))
        self._best_conf = best_conf

        # protocol decision
        evt = self.matcher.update(obs, t)
        if evt:
            events.append(evt)
            self._handle_event(evt)
        self.matcher.clear_expired_error_flags()

        # motion intensity (always computed for the graph; the overlay is optional)
        motion_val, heat = 0.0, None
        if self.motion is not None:
            mr = self.motion.update(frame_bgr)
            motion_val, heat = mr.intensity, mr.heat

        # frame rate
        if self._last_t is not None:
            self._ema["frame"].add((t - self._last_t) * 1000)
        self._last_t = t
        fps = 1000.0 / self._ema["frame"].v if self._ema["frame"].v else 0.0
        stats = {"fps": fps, "pose_ms": pose_ms, "detect_ms": detect_ms, "calib_ms": calib_ms}

        out = frame_bgr
        if self.draw:
            base = frame_bgr.copy()
            if heat is not None and self.show_heat:
                base = MotionHeat.render(base, heat)
            out = self._annotate(base, result, views, calibrated, fps)
        return FrameOutput(out, events, views, list(self._dets), calibrated,
                           self.matcher.dwell_progress(t), stats, motion_val)

    # ------------------------------------------------------------ helpers
    def _to_norm(self, p, w, h):
        if self._H is not None:
            return RackCalibrator.to_rack_space(p, self._H)
        return (p[0] / w, p[1] / h)

    def _to_px(self, p, w, h):
        if self._Hinv is not None:
            return RackCalibrator.to_pixel_space(p, self._Hinv)
        return (p[0] * w, p[1] * h)

    def _rel_t(self) -> float:
        return round(self.clock() - (self._t_first if self._t_first is not None else self.clock()), 2)

    def _handle_event(self, evt: MatchEvent):
        step = self.matcher.steps[evt.step_index] if 0 <= evt.step_index < len(self.matcher.steps) else None
        if evt.kind == "COMPLETE":
            self.counters["manual_complete" if evt.mode == "manual" else "auto_complete"] += 1
            conf = 1.0
            if step and step.tool and evt.mode == "auto":
                conf = getattr(self, "_best_conf", {}).get(step.tool, 1.0)
            if self.logger and step:
                self.logger.append(step.id, step.label, step.label, "OK", conf,
                                   {"mode": evt.mode, "experiment": self.cfg.experiment_id,
                                    "evidence": evt.evidence, "t": self._rel_t()})
            if self.voice:
                if self.matcher.finished:
                    self.voice.speak("Experiment complete. All steps verified.")
                else:
                    self.voice.speak(f"Step {evt.step_index + 1} complete. Next: {self.matcher.next_prompt()}.")
        elif evt.kind == "ERROR":
            self.counters["manual_errors" if evt.mode == "manual" else "errors"] += 1
            if self.logger:
                detected = {"out_of_sequence": "out-of-sequence action",
                            "wrong_tool": "wrong tool in hand",
                            "manual": "manual error check"}.get(evt.error_type, "error")
                self.logger.append(step.id if step else None, step.label if step else None,
                                   detected, "ERROR", 1.0,
                                   {"mode": evt.mode, "error_type": evt.error_type,
                                    "experiment": self.cfg.experiment_id, "evidence": evt.evidence,
                                    "detail": evt.detail, "t": self._rel_t()})
            if self.voice and step:
                lead = "Alert. Wrong tool." if evt.error_type == "wrong_tool" else "Alert. Out of sequence."
                self.voice.speak(f"{lead} Expected: {step.prompt}.")
        for cb in list(self.listeners):
            try:
                cb(evt)
            except Exception:
                pass

    # ------------------------------------------------------------ drawing
    def _annotate(self, img, result, views, calibrated, fps):
        h, w = img.shape[:2]
        cur = self.matcher.current_step
        # zones
        for s in self.cfg.steps:
            x, y, zw, zh = s.zone
            corners = [(x, y), (x + zw, y), (x + zw, y + zh), (x, y + zh)]
            pts = np.array([self._to_px(c, w, h) for c in corners], dtype=np.int32).reshape(-1, 1, 2)
            is_cur = cur is not None and s.id == cur.id
            st = self.matcher.status[s.id]
            color = {StepStatus.DONE: GREEN, StepStatus.ERROR: RED}.get(st, TEAL if is_cur else GREY)
            cv2.polylines(img, [pts], True, color, 3 if is_cur else 1, cv2.LINE_AA)
            tx, ty = pts[0][0]
            cv2.putText(img, str(s.id + 1), (int(tx) + 4, int(ty) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        # tools
        held_tools = {t for v in views for t in v.tools}
        for d in self._dets:
            x1, y1, x2, y2 = [int(v) for v in d.bbox]
            in_hand = d.tool in held_tools
            color = GREEN if in_hand else AMBER
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            disp = self.cfg.tools[d.tool].display if d.tool in self.cfg.tools else d.tool
            label = f"{disp} ({d.class_name} {d.confidence:.2f})" + ("  IN HAND" if in_hand else "")
            cv2.rectangle(img, (x1, y1 - 18), (x1 + 8 * len(label) + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        img = self.backend.draw(img, result)
        # HUD
        cv2.rectangle(img, (0, 0), (w, 30), (24, 24, 24), -1)
        msg = (f"Step {self.matcher.current_index + 1}/{len(self.cfg.steps)}: {self.matcher.next_prompt()}"
               if not self.matcher.finished else "All steps verified")
        cv2.putText(img, msg, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        tag = "rack-calibrated" if calibrated else "frame-space (no markers)"
        cv2.putText(img, f"{fps:4.1f} fps | {tag}", (w - 270, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        prog = self.matcher.dwell_progress(self.clock())
        if prog > 0:
            cv2.rectangle(img, (0, h - 6), (int(w * prog), h), TEAL, -1)
        return img
