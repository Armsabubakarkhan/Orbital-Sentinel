"""
Session: builds every component from one options object and runs the
capture loop. The GUI worker thread and the headless runner both use it,
so there is a single code path for live camera and recorded-video replay.

Replay uses video time (frame index / source fps) as the clock, so dwell
and cooldown behave the same as they did when the video was recorded,
regardless of how fast this computer processes it.
"""
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2

from .calibration import RackCalibrator
from .config import ProtocolConfig, load_protocol
from .motion import MotionHeat
from .object_detector import NullDetector, ObjectDetector, OnnxYoloDetector, load_class_names
from .pipeline import FrameOutput, Pipeline
from .pose_backend import PoseBackend
from .report import build_report
from .structured_logger import StructuredLogger
from .telemetry import LinkSim, TelemetrySender, parse_target
from .video_manager import VideoManager
from .voice_alerts import VoiceAlertEngine

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL = ROOT / "config" / "protocol_bas_exp07.json"
DEFAULT_MODEL = ROOT / "models" / "yolov8n_416.onnx"


@dataclass
class Options:
    protocol: str = str(DEFAULT_PROTOCOL)
    camera: int = 0
    video: Optional[str] = None
    backend: str = "mediapipe"          # mediapipe | mock
    detector: str = "onnx"              # onnx | none
    model: str = str(DEFAULT_MODEL)
    classes: Optional[str] = None
    conf: Optional[float] = None
    detect_every: int = 2
    stream_ip: Optional[str] = None
    stream_port: int = 5005
    stream_profile: str = "full"
    output_dir: str = str(ROOT / "output")
    calibration: bool = True
    voice: bool = True
    pace: bool = False                  # replay at the recorded speed (the GUI does; headless does not)
    heat: bool = True                   # motion heat overlay on the video
    telemetry: Optional[str] = None     # 'host:port' of the ground station
    link_delay_ms: float = 0.0
    link_kbps: float = 0.0


def build_backend(name: str) -> PoseBackend:
    if name == "mediapipe":
        from .pose_backend import MediaPipeBackend
        return MediaPipeBackend()
    if name == "mock":
        from .pose_backend import DetectionResult, ScriptedBackend
        return ScriptedBackend([DetectionResult(hands=[], pose={})])
    raise ValueError(f"unknown backend '{name}'")


def build_detector(opt: Options, cfg: ProtocolConfig) -> ObjectDetector:
    if opt.detector == "none":
        return NullDetector()
    names = load_class_names(opt.classes) if opt.classes else None
    return OnnxYoloDetector(opt.model, names, conf_threshold=opt.conf or cfg.detect_confidence,
                            allowed_classes=cfg.all_detector_classes())


class Session:
    def __init__(self, opt: Options,
                 on_frame: Optional[Callable[[FrameOutput], None]] = None,
                 on_voice_text: Optional[Callable[[str], None]] = None,
                 on_spoken: Optional[Callable[[str, float, bool], None]] = None,
                 backend: Optional[PoseBackend] = None):
        self.opt = opt
        self.cfg = load_protocol(opt.protocol)
        self.on_frame = on_frame
        out = Path(opt.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = str(out / f"run_{stamp}.jsonl")
        self.logger = StructuredLogger(self.log_path)
        self.voice = VoiceAlertEngine(on_fallback_text=on_voice_text, on_spoken=on_spoken,
                                      enabled=opt.voice)
        self.video = VideoManager(opt.output_dir, opt.stream_ip, opt.stream_port, opt.stream_profile)
        self.backend = backend or build_backend(opt.backend)
        self.detector = build_detector(opt, self.cfg)
        self.calibrator = RackCalibrator() if opt.calibration else None
        self._video_time = 0.0
        self.pipeline = Pipeline(self.cfg, self.backend, self.detector, self.calibrator,
                                 self.logger, self.voice, detect_every=opt.detect_every,
                                 clock=self._clock if opt.video else time.monotonic,
                                 motion=MotionHeat(), show_heat=opt.heat)
        self.pipeline.listeners.append(self._on_match_event)
        self.link = LinkSim(opt.link_delay_ms, opt.link_kbps, True)
        self.sender: Optional[TelemetrySender] = None
        self.session_id = stamp
        if opt.telemetry:
            host, port = parse_target(opt.telemetry)
            self.sender = TelemetrySender(host, port, stamp, str(out / f"outbox_{stamp}.jsonl"), self.link)
        self._ref = VideoManager(opt.output_dir, profile="low")
        self.ref_video_bytes = 0
        self._last_ref = -1e9
        self._last_tick = -1e9
        self._t0_clock = None
        self.intensity_history = []        # (t, intensity) once per second
        self._stop = False
        self.last_stats: Dict[str, float] = {}
        self.frames = 0
        self.source_desc = f"video file {Path(opt.video).name}" if opt.video else f"camera {opt.camera}"

    def _clock(self) -> float:
        return self._video_time

    def _now(self) -> float:
        return self.pipeline.clock()

    def _rel(self) -> float:
        if self._t0_clock is None:
            self._t0_clock = self._now()
        return self._now() - self._t0_clock

    # ---- telemetry --------------------------------------------------------
    def _send_hello(self):
        if self.sender:
            self.sender.enqueue("hello", experiment=self.cfg.experiment_id, name=self.cfg.name,
                                steps=[{"id": s.id, "label": s.label, "zone": list(s.zone)} for s in self.cfg.steps],
                                source=self.source_desc)

    def _on_match_event(self, evt):
        if not self.sender:
            return
        self.sender.enqueue("event", kind=evt.kind, step=evt.step_index, mode=evt.mode,
                            error_type=evt.error_type, detail=evt.detail, t=round(self._rel(), 2))
        if evt.kind == "COMPLETE" and self.pipeline.matcher.finished:
            self.sender.enqueue("complete", t=round(self._rel(), 2))

    def _after_frame(self, out: FrameOutput, frame):
        t = self._rel()
        if t - self._last_tick >= 1.0:
            self._last_tick = t
            self.intensity_history.append((round(t, 2), round(out.motion, 3)))
            if self.sender:
                m = self.pipeline.matcher
                self.sender.enqueue("tick", t=round(t, 2), step=m.current_index,
                                    status=[m.status[s.id].value for s in self.cfg.steps],
                                    intensity=round(out.motion, 3), calibrated=out.calibrated,
                                    hands=[[round(v.point_norm[0], 3), round(v.point_norm[1], 3)] for v in out.hands],
                                    fps=round(out.stats.get("fps", 0.0), 1))
        if t - self._last_ref >= 0.2:       # reference: bytes of a low-profile video of the same session
            self._last_ref = t
            self.ref_video_bytes += len(self._ref.encode_for_stream(frame))

    def telemetry_stats(self) -> Dict:
        d = {"enabled": self.sender is not None, "ref_video_bytes": self.ref_video_bytes}
        if self.sender:
            d.update(self.sender.stats())
        return d

    def stop(self):
        self._stop = True

    def _open(self) -> cv2.VideoCapture:
        if self.opt.video:
            cap = cv2.VideoCapture(self.opt.video)
        else:
            cap = cv2.VideoCapture(self.opt.camera, cv2.CAP_DSHOW) if _is_windows() \
                else cv2.VideoCapture(self.opt.camera)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if not cap.isOpened():
            raise RuntimeError("Could not open the video source: " + self.source_desc)
        return cap

    def run(self, max_seconds: Optional[float] = None) -> Dict:
        """Blocking capture loop. Returns a summary dict when finished."""
        cap = self._open()
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if src_fps < 1 or src_fps > 120:
            src_fps = 30.0
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError("The video source opened but returned no frames: " + self.source_desc)
        h, w = frame.shape[:2]
        self.video.start(w, h, fps=min(src_fps, 25.0))
        self.pipeline.announce_start()
        self._send_hello()
        t_begin = time.monotonic()
        fps_sum, fps_n = 0.0, 0
        wall0 = time.monotonic()
        try:
            while not self._stop:
                if self.opt.video:
                    self._video_time = self.frames / src_fps
                out = self.pipeline.process(frame)
                self.frames += 1
                self.last_stats = dict(out.stats, stream_kbps=self.video.stream_kbps)
                if out.stats.get("fps"):
                    fps_sum += out.stats["fps"]; fps_n += 1
                self.video.write(out.frame)
                self._after_frame(out, frame)
                if self.on_frame:
                    self.on_frame(out)
                if max_seconds and time.monotonic() - t_begin >= max_seconds:
                    break
                if self.opt.video and self.opt.pace:
                    lag = self.frames / src_fps - (time.monotonic() - wall0)
                    if lag > 0:
                        time.sleep(min(lag, 0.25))
                ok, frame = cap.read()
                if not ok:
                    break
        finally:
            cap.release()
            self.video.stop()
            if self.sender:
                self.sender.enqueue("bye", t=round(self._rel(), 2), frames=self.frames)
        if fps_n:
            self.last_stats["fps"] = fps_sum / fps_n
        return self.summary()

    def summary(self) -> Dict:
        return {"frames": self.frames, "steps_done": sum(1 for e in self.logger.read_all()
                                                         if e.get("status") == "OK" and e.get("step_id") is not None),
                "total_steps": len(self.cfg.steps), "log": self.log_path,
                "video": self.video.recording_path, "counters": dict(self.pipeline.counters),
                "stats": dict(self.last_stats), "telemetry": self.telemetry_stats()}

    def write_report(self, path: Optional[str] = None) -> str:
        html = build_report(self.cfg, self.logger.read_all(), self.last_stats, self.detector.name,
                            self.source_desc, list(self.voice.latencies_ms), self.video.recording_path,
                            intensity=list(self.intensity_history), telemetry=self.telemetry_stats())
        p = Path(path) if path else Path(self.log_path).with_suffix(".html")
        p.write_text(html, encoding="utf-8")
        return str(p)

    def close(self):
        if self.sender:
            self.sender.close(1.5)
        self.voice.close()
        self.backend.close()


def _is_windows() -> bool:
    import sys
    return sys.platform.startswith("win")
