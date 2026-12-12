"""
Pre-demo self-check. Run it before the jury arrives: every line is a
real test on this computer (not a status label), and the exit code is
non-zero if anything critical failed.
"""
import importlib
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

from .session import Options

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def _check_python() -> Tuple[str, str]:
    v = sys.version_info
    ok = (3, 9) <= (v.major, v.minor) <= (3, 12)
    return (PASS if ok else WARN, f"Python {v.major}.{v.minor}.{v.micro}" +
            ("" if ok else " (MediaPipe legacy API is tested on 3.9 to 3.12)"))


def _check_imports() -> Tuple[str, str]:
    missing = []
    for m in ("cv2", "numpy", "mediapipe", "PyQt5", "pyttsx3"):
        try:
            importlib.import_module(m)
        except Exception as e:
            missing.append(f"{m} ({type(e).__name__})")
    if missing:
        return FAIL, "missing: " + ", ".join(missing)
    return PASS, "all required packages import"


def _check_mediapipe_api() -> Tuple[str, str]:
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        return FAIL, "this MediaPipe build has no 'solutions' API; install mediapipe>=0.10.14,<0.10.30"
    return PASS, f"MediaPipe {mp.__version__} with solutions API"


def _check_aruco() -> Tuple[str, str]:
    import cv2
    ok = hasattr(cv2, "aruco")
    return (PASS, "cv2.aruco available") if ok else (FAIL, "install opencv-contrib-python (not opencv-python)")


def _check_protocol(opt: Options) -> Tuple[str, str]:
    from .config import load_protocol
    cfg = load_protocol(opt.protocol)
    return PASS, f"{cfg.experiment_id}: {len(cfg.steps)} steps valid"


def _check_model(opt: Options) -> Tuple[str, str]:
    from .config import load_protocol
    from .session import build_detector
    cfg = load_protocol(opt.protocol)
    det = build_detector(opt, cfg)
    frame = np.full((480, 640, 3), 90, np.uint8)
    det.detect(frame)                       # warm-up
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); det.detect(frame); t.append((time.perf_counter() - t0) * 1000)
    ms = sorted(t)[len(t) // 2]
    status = PASS if ms < 250 else WARN
    note = "" if ms < 250 else "  (slow: use the 416 model or --detect-every 3)"
    return status, f"{Path(opt.model).name} loads, median {ms:.0f} ms per inference{note}"


def _check_mediapipe_init() -> Tuple[str, str]:
    from .pose_backend import MediaPipeBackend
    b = MediaPipeBackend()
    t0 = time.perf_counter()
    b.process(np.zeros((480, 640, 3), np.uint8))
    b.close()
    return PASS, f"hands + pose initialise, first frame {(time.perf_counter() - t0) * 1000:.0f} ms"


def _check_tts() -> Tuple[str, str]:
    from .voice_alerts import VoiceAlertEngine
    spoken = []
    v = VoiceAlertEngine(on_spoken=lambda text, ms, audible: spoken.append((ms, audible)))
    v.speak("Orbital Sentinel voice check.")
    v.wait_idle(8)
    v.close()
    if v.available and spoken:
        return PASS, f"offline speech engine ready, dispatch {spoken[0][0]:.0f} ms (listen: you should have heard it)"
    return WARN, "no offline speech engine: alerts will show as on-screen text only. " + (v.init_error or "")


def _check_camera(opt: Options) -> Tuple[str, str]:
    from .session import Session
    s = Session.__new__(Session)
    s.opt = opt; s.source_desc = f"camera {opt.camera}"
    cap = Session._open(s)
    ok, fr = cap.read(); cap.release()
    if not ok:
        return FAIL, "camera opened but gave no frame"
    return PASS, f"camera {opt.camera} delivers {fr.shape[1]}x{fr.shape[0]} frames"


def _check_calibration_roundtrip() -> Tuple[str, str]:
    import cv2
    from .calibration import RackCalibrator
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    canvas = np.full((600, 800, 3), 255, np.uint8)
    pos = {0: (40, 40), 1: (660, 40), 2: (660, 460), 3: (40, 460)}
    for i, (x, y) in pos.items():
        m = cv2.aruco.generateImageMarker(d, i, 100)
        canvas[y:y + 100, x:x + 100] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    r = RackCalibrator().detect(canvas)
    return (PASS, "synthetic marker image calibrates") if r.calibrated else (FAIL, "ArUco calibration failed on a synthetic image")


def _check_telemetry() -> Tuple[str, str]:
    from .telemetry import TelemetryReceiver, TelemetrySender
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    tx = TelemetrySender("127.0.0.1", rx.port, "selfcheck")
    try:
        for i in range(5):
            tx.enqueue("tick", n=i)
        ok = tx.flush(4.0) and len(rx.messages) == 5 and not rx.gaps
    finally:
        tx.close(0.2); rx.close()
    return (PASS, "station to base link works on this computer (loopback, 5 of 5 messages acknowledged)") if ok \
        else (FAIL, "loopback telemetry failed: check the firewall and that Python may open local ports")


def _check_motion() -> Tuple[str, str]:
    from .motion import MotionHeat
    m = MotionHeat()
    a = np.full((240, 320, 3), 60, np.uint8); b = a.copy(); b[80:160, 100:180] = 220
    m.update(a); r = m.update(b)
    return (PASS, f"motion heat map works (test intensity {r.intensity:.2f})") if r.intensity > 0.05 \
        else (FAIL, "motion heat map produced no response on a test image")


def _check_qt() -> Tuple[str, str]:
    from PyQt5 import QtCore
    return PASS, f"PyQt5 {QtCore.PYQT_VERSION_STR}, Qt {QtCore.QT_VERSION_STR}"


def _check_output(opt: Options) -> Tuple[str, str]:
    p = Path(opt.output_dir); p.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p, delete=True):
        pass
    return PASS, f"output folder writable: {p}"


def _check_video_writer(opt: Options) -> Tuple[str, str]:
    import cv2
    with tempfile.TemporaryDirectory() as d:
        pth = str(Path(d) / "t.mp4")
        w = cv2.VideoWriter(pth, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        ok = w.isOpened()
        for _ in range(3):
            w.write(np.zeros((240, 320, 3), np.uint8))
        w.release()
        return (PASS, "MP4 recording works") if ok else (FAIL, "cannot write MP4 files")


def run_selfcheck(opt: Options, include_camera: bool = True, out=print) -> int:
    checks: List[Tuple[str, Callable[[], Tuple[str, str]], bool]] = [
        ("Python", _check_python, False),
        ("Packages", _check_imports, True),
        ("MediaPipe API", _check_mediapipe_api, True),
        ("ArUco module", _check_aruco, True),
        ("Protocol file", lambda: _check_protocol(opt), True),
        ("Object model", lambda: _check_model(opt), True),
        ("Hand/pose init", _check_mediapipe_init, True),
        ("Rack calibration", _check_calibration_roundtrip, True),
        ("Voice alerts", _check_tts, False),
        ("Motion heat map", _check_motion, True),
        ("Base station link", _check_telemetry, True),
        ("Desktop UI", _check_qt, True),
        ("Output folder", lambda: _check_output(opt), True),
        ("Video recording", lambda: _check_video_writer(opt), True),
    ]
    if include_camera and not opt.video:
        checks.append(("Camera", lambda: _check_camera(opt), True))
    failed = 0
    out("Orbital Sentinel self-check")
    out("-" * 72)
    for name, fn, critical in checks:
        try:
            status, msg = fn()
        except Exception as e:
            status, msg = (FAIL if critical else WARN), f"{type(e).__name__}: {e}"
        if status == FAIL:
            failed += 1
        out(f"[{status}] {name:<17} {msg}")
    out("-" * 72)
    out("RESULT: " + ("READY for the demo" if failed == 0 else f"{failed} critical problem(s), fix before presenting"))
    return 1 if failed else 0
