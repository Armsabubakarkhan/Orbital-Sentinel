"""End-to-end through Pipeline: tracking -> containment -> protocol -> log/voice,
driven by scripted hands and detections with an injected clock."""
import numpy as np
from pathlib import Path

from src.config import load_protocol
from src.object_detector import Detection, ObjectDetector
from src.pipeline import Pipeline
from src.pose_backend import DetectionResult, Hand, PoseBackend
from src.structured_logger import StructuredLogger

ROOT = Path(__file__).parent.parent
W, H = 640, 480
CENTERS = {0: (0.17, 0.74), 1: (0.50, 0.50), 2: (0.50, 0.50), 3: (0.83, 0.50), 4: (0.765, 0.15)}


class Live(PoseBackend):
    name = "live-script"
    def __init__(self): self.pos = None
    def process(self, frame):
        if self.pos is None:
            return DetectionResult(hands=[], pose={})
        cx, cy = self.pos[0] * W, self.pos[1] * H
        pts = np.array([[cx + (i % 5 - 2) * 4, cy + (i // 5 - 2) * 4] for i in range(21)], float)
        return DetectionResult(hands=[Hand(pts)], pose={})


class LiveDet(ObjectDetector):
    name = "live-det"
    def __init__(self): self.items = []
    def detect(self, frame):
        return list(self.items)


def setup(tmp_path):
    cfg = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")
    be, det = Live(), LiveDet()
    log = StructuredLogger(str(tmp_path / "l.jsonl"))
    t = {"now": 0.0}
    p = Pipeline(cfg, be, det, None, log, None, detect_every=1, clock=lambda: t["now"], draw=False)
    return cfg, be, det, log, t, p


def hold(p, be, det, t, pos, tool_cls, seconds):
    be.pos = pos
    if tool_cls is None:
        det.items = []
    else:
        cx, cy = pos[0] * W, pos[1] * H
        det.items = [Detection(tool_cls, 0.8, (cx - 40, cy - 40, cx + 40, cy + 40), None)]
    frame = np.zeros((H, W, 3), np.uint8)
    events = []
    for _ in range(int(seconds / 0.1) + 1):
        t["now"] += 0.1
        events += p.process(frame).events
    return events


TOOLS = {0: "bottle", 1: "cup", 2: "scissors", 3: "scissors", 4: "remote"}


def test_correct_run_completes_all_five_steps_automatically(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    for i in range(5):
        # hand travels through empty space between steps
        hold(p, be, det, t, (0.5, 0.95), None, 0.3)
        hold(p, be, det, t, CENTERS[i], TOOLS[i], 1.6)
    assert p.matcher.finished
    rows = [r for r in log.read_all() if r["status"] == "OK"]
    assert [r["step_id"] for r in rows] == [0, 1, 2, 3, 4]
    assert all(r["mode"] == "auto" for r in rows)
    assert p.counters["errors"] == 0 and p.counters["auto_complete"] == 5


def test_skipping_a_step_raises_one_out_of_sequence_alert_and_does_not_advance(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    hold(p, be, det, t, CENTERS[3], TOOLS[3], 5.0)          # jumps to step 4 first
    errs = [r for r in log.read_all() if r["status"] == "ERROR"]
    assert len(errs) == 1 and errs[0]["error_type"] == "out_of_sequence"
    assert p.matcher.current_index == 0


def test_hand_in_zone_without_the_tool_does_not_complete(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    hold(p, be, det, t, CENTERS[0], None, 4.0)
    assert p.matcher.current_index == 0 and p.counters["auto_complete"] == 0


def test_tool_held_outside_its_zone_does_not_complete(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    hold(p, be, det, t, (0.9, 0.9), "bottle", 4.0)
    assert p.matcher.current_index == 0


def test_manual_override_is_logged_as_manual(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    p.request("complete")
    hold(p, be, det, t, None if False else (0.5, 0.95), None, 0.3)
    rows = [r for r in log.read_all() if r["status"] == "OK"]
    assert rows and rows[0]["mode"] == "manual" and p.counters["manual_complete"] == 1


def test_reset_returns_to_step_one(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    p.request("complete"); p.request("complete")
    hold(p, be, det, t, (0.5, 0.95), None, 0.2)
    assert p.matcher.current_index == 2
    p.request("reset")
    hold(p, be, det, t, (0.5, 0.95), None, 0.2)
    assert p.matcher.current_index == 0


def test_voice_receives_step_and_alert_text(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    class V:
        def __init__(self): self.said = []
        def speak(self, s): self.said.append(s)
    p.voice = V()
    hold(p, be, det, t, CENTERS[0], "bottle", 1.6)
    hold(p, be, det, t, CENTERS[3], "scissors", 3.0)
    assert any(s.startswith("Step 1 complete") for s in p.voice.said)
    assert any(s.startswith("Alert. Out of sequence") for s in p.voice.said)


def test_frame_without_hands_or_detections_is_safe(tmp_path):
    cfg, be, det, log, t, p = setup(tmp_path)
    out = p.process(np.zeros((H, W, 3), np.uint8))
    assert out.hands == [] and out.events == []
