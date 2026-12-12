import socket, json
import numpy as np
from pathlib import Path
from src.config import load_protocol
from src.report import build_report
from src.structured_logger import StructuredLogger
from src.stream_protocol import pack_frame, Reassembler, MAX_UDP_PAYLOAD
from src.video_manager import VideoManager

ROOT = Path(__file__).parent.parent
cfg = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")


def test_logger_roundtrip_extra_fields_and_corrupt_tail(tmp_path):
    lg = StructuredLogger(str(tmp_path / "log.jsonl"))
    lg.append(0, "Retrieve sample vial", "Retrieve sample vial", "OK", 0.91, {"mode": "auto"})
    lg.append(1, "Open sample container", "out-of-sequence action", "ERROR")
    with (tmp_path / "log.jsonl").open("a") as f:
        f.write('{"half written')                       # simulated abrupt shutdown
    rows = lg.read_all()
    assert len(rows) == 2
    assert rows[0]["mode"] == "auto" and rows[0]["confidence"] == 0.91
    assert set(rows[1]) >= {"timestamp", "step_id", "expected_step", "detected_action", "status", "confidence"}
    lg.clear(); assert lg.read_all() == []


def test_report_contains_steps_errors_and_only_measured_numbers():
    entries = [
        {"timestamp": "2026-01-01T00:00:00Z", "step_id": 0, "expected_step": "Retrieve sample vial",
         "status": "OK", "mode": "auto"},
        {"timestamp": "2026-01-01T00:00:09Z", "step_id": 1, "expected_step": "Open sample container",
         "detected_action": "out-of-sequence action", "status": "ERROR", "mode": "auto", "detail": "x"},
    ]
    html = build_report(cfg, entries, {"fps": 12.34}, "yolov8-onnx", "camera 0", [40.0, 60.0])
    assert "1 / 5" in html and "out-of-sequence action" in html and "12.3" in html and "50 ms" in html
    assert "not reached" in html
    assert "precision and recall are not part of this report" in html
    assert "stream data rate" not in html.lower()        # not measured -> not shown


def test_stream_chunking_roundtrip_large_frame():
    data = bytes(range(256)) * 1000                      # 256 kB -> several UDP chunks
    pkts = pack_frame(7, data)
    assert len(pkts) > 1 and all(len(p) <= MAX_UDP_PAYLOAD + 6 for p in pkts)
    asm = Reassembler(); out = None
    for p in reversed(pkts):                             # out-of-order delivery
        out = asm.feed(p) or out
    assert out == data


def test_reassembler_drops_stale_partial_frames():
    asm = Reassembler(max_pending=3)
    for fid in range(10):
        asm.feed(pack_frame(fid, b"x" * (MAX_UDP_PAYLOAD + 10))[0])   # first chunk only
    assert len(asm.buffers) <= 3


def test_udp_loopback_stream_delivers_a_decodable_frame(tmp_path):
    import cv2
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
    port = rx.getsockname()[1]
    vm = VideoManager(str(tmp_path), stream_ip="127.0.0.1", stream_port=port, profile="full")
    vm.start(640, 480)
    frame = (np.random.RandomState(1).rand(480, 640, 3) * 255).astype(np.uint8)
    vm.write(frame)
    asm = Reassembler(); jpeg = None
    while jpeg is None:
        jpeg = asm.feed(rx.recv(65536))
    vm.stop(); rx.close()
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (480, 640, 3)
    assert vm.frames_written == 1 and vm.bytes_sent > 0


def test_low_bandwidth_profile_is_smaller_and_downscaled(tmp_path):
    import cv2
    frame = (np.random.RandomState(2).rand(480, 640, 3) * 255).astype(np.uint8)
    frame = cv2.GaussianBlur(frame, (0, 0), 3)           # realistic, compressible content
    full = VideoManager(str(tmp_path / "a"), profile="full").encode_for_stream(frame)
    low = VideoManager(str(tmp_path / "b"), profile="low").encode_for_stream(frame)
    assert len(low) < len(full) * 0.25
    img = cv2.imdecode(np.frombuffer(low, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 320


def test_local_recording_stays_full_resolution_in_low_profile(tmp_path):
    import cv2
    vm = VideoManager(str(tmp_path), profile="low")
    path = vm.start(640, 480, fps=10)
    for _ in range(5):
        vm.write(np.zeros((480, 640, 3), np.uint8))
    vm.stop()
    cap = cv2.VideoCapture(path)
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640 and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480
    cap.release()


def test_invalid_profile_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        VideoManager(str(tmp_path), profile="turbo")
