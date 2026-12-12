import cv2, numpy as np
from pathlib import Path
from src.session import Options, Session
from src.selfcheck import run_selfcheck, _check_protocol, _check_calibration_roundtrip, _check_model

ROOT = Path(__file__).parent.parent


def _video(path, n=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
    for _ in range(n):
        w.write(np.full((240, 320, 3), 60, np.uint8))
    w.release()


def test_headless_video_replay_with_real_model_runs_and_writes_outputs(tmp_path):
    v = tmp_path / "in.mp4"; _video(v)
    s = Session(Options(video=str(v), backend="mock", voice=False, calibration=False,
                        output_dir=str(tmp_path / "out")))
    summ = s.run()
    s.close()
    assert summ["frames"] == 30 and summ["steps_done"] == 0
    assert Path(summ["video"]).exists() and Path(summ["log"]).exists()
    assert summ["stats"]["detect_ms"] > 0                 # real ONNX model really ran
    rep = Path(s.write_report())
    assert rep.exists() and "Orbital Sentinel session report" in rep.read_text(encoding="utf-8")


def test_missing_video_gives_clear_error(tmp_path):
    import pytest
    s = Session(Options(video=str(tmp_path / "nope.mp4"), backend="mock", voice=False,
                        output_dir=str(tmp_path / "o")))
    with pytest.raises(RuntimeError, match="Could not open"):
        s.run()
    s.close()


def test_selfcheck_pieces():
    o = Options()
    assert _check_protocol(o)[0] == "PASS"
    assert _check_calibration_roundtrip()[0] == "PASS"
    assert _check_model(o)[0] in ("PASS", "WARN")


def test_selfcheck_returns_nonzero_when_protocol_is_broken(tmp_path):
    bad = tmp_path / "bad.json"; bad.write_text("{}")
    lines = []
    code = run_selfcheck(Options(protocol=str(bad), output_dir=str(tmp_path)), include_camera=False, out=lines.append)
    assert code == 1 and any("[FAIL] Protocol file" in l for l in lines)


def test_printed_rack_mat_calibrates_and_zone_centres_map_back(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from make_rack_mat import build, W, H
    from src.calibration import RackCalibrator
    img = build(str(ROOT / "config" / "protocol_bas_exp07.json"))
    small = cv2.resize(img, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
    r = RackCalibrator().detect(small)
    assert r.calibrated
    # rack-space (0.5, 0.5) must land at the page centre of the marker rectangle
    px = RackCalibrator.to_pixel_space((0.5, 0.5), r.inverse_homography)
    assert abs(px[0] - small.shape[1] / 2) < 6 and abs(px[1] - small.shape[0] / 2) < 6


def test_new_selfcheck_items_pass():
    from src.selfcheck import _check_telemetry, _check_motion, _check_qt
    assert _check_telemetry()[0] == "PASS"
    assert _check_motion()[0] == "PASS"
    assert _check_qt()[0] == "PASS"
