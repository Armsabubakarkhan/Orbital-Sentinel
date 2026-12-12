import os, time
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
from PyQt5 import QtWidgets, QtCore, QtGui

from src import theme, session as S
from src.session import Options, Session
from src.telemetry import TelemetryReceiver
from src.widgets import Rack3D, IntensityGraph, StepRail
from src.config import load_protocol
from pathlib import Path
from tests.scripted import ScriptedHand, write_video

ROOT = Path(__file__).parent.parent
CFG = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")


@pytest.fixture(scope="module")
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    a.setStyleSheet(theme.QSS)
    return a


def _pump(app, cond, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_rack3d_renders_and_active_zone_rises_and_done_sinks(app):
    r = Rack3D(); r.resize(500, 360); r.set_protocol(CFG.steps)
    r.set_state(["active", "pending", "pending", "pending", "pending"], [(0.2, 0.7)], True)
    for _ in range(60):
        r._tick()
    z = {tuple(z["steps"]): z for z in r._zones}
    assert z[(0,)]["h"] > z[(3,)]["h"] + 0.1                 # active block is taller than a pending one
    r.set_state(["done", "active", "pending", "pending", "pending"], [], True)
    for _ in range(60):
        r._tick()
    assert z[(0,)]["h"] < 0.05 and z[(0,)]["status"] == "done"
    img = r.grab().toImage()
    colours = {img.pixelColor(x, y).name() for x in range(0, 500, 7) for y in range(0, 360, 7)}
    assert len(colours) > 8                                   # not a blank widget


def test_rack3d_drag_rotates_and_pauses_autosway(app):
    r = Rack3D(); r.resize(400, 300); r.set_protocol(CFG.steps)
    yaw0, pitch0 = r.cam.yaw, r.cam.pitch
    ev = lambda t, x, y: QtGui.QMouseEvent(t, QtCore.QPointF(x, y), QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    r.mousePressEvent(ev(QtCore.QEvent.MouseButtonPress, 100, 100))
    r.mouseMoveEvent(ev(QtCore.QEvent.MouseMove, 160, 120))
    r.mouseReleaseEvent(ev(QtCore.QEvent.MouseButtonRelease, 160, 120))
    assert r.cam.yaw != yaw0 and r.cam.pitch != pitch0
    held = r.cam.yaw
    r._tick()
    assert r.cam.yaw == held                                  # auto sway is paused after a drag


def test_graph_and_rail_render(app):
    g = IntensityGraph(); g.resize(500, 140)
    for i in range(90):
        g.add_point(i, (i % 10) / 10)
    g.add_marker(80, "ok", "1"); g.add_marker(85, "err", "!")
    assert g.grab().width() == 500
    rail = StepRail(); rail.resize(800, 70); rail.set_protocol([s.label for s in CFG.steps])
    rail.set_state(["done", "active", "pending", "pending", "pending"], 0.5)
    assert rail.grab().width() == 800


def test_station_window_builds_with_five_steps(app, tmp_path):
    from src.gui import MainWindow
    w = MainWindow(Options(backend="mock", detector="none", voice=False, output_dir=str(tmp_path)))
    w.show(); app.processEvents()
    assert len(w.rail.labels) == 5 and "BAS-EXP-07" in w.exp_lbl.text()
    assert w.btn_ok.isEnabled() is False                      # manual buttons need a running session
    w.close()


def test_end_to_end_station_gui_to_base_station_window(app, tmp_path, monkeypatch):
    """Real Session in the GUI worker, scripted hand through the five zones, real TCP to the
    base station window. Every step must be verified, shown in both windows and logged."""
    from src.gui import MainWindow
    from src.ground import GroundWindow
    monkeypatch.setattr(S, "build_backend", lambda n: ScriptedHand())
    vid = write_video(tmp_path / "in.mp4")
    gw = GroundWindow(port=0, log_dir=str(tmp_path), host="127.0.0.1")
    port = gw.rx.port
    opt = Options(video=vid, backend="mock", detector="none", voice=False, calibration=False,
                  output_dir=str(tmp_path / "out"), telemetry=f"127.0.0.1:{port}")
    win = MainWindow(opt); win.pace_replay = False; win.show(); win.ground = gw
    win.start()
    assert _pump(app, lambda: win.worker is not None and not win.worker.isRunning(), 60)
    s = win.worker.session
    assert s.summary()["steps_done"] == 5
    assert _pump(app, lambda: any(m["type"] == "bye" for m in gw.rx.messages), 10)
    types = [m["type"] for m in gw.rx.messages]
    assert types[0] == "hello" and types[-1] == "bye" and "complete" in types
    assert sum(1 for m in gw.rx.messages if m["type"] == "event" and m["kind"] == "COMPLETE") == 5
    assert gw.rx.gaps == [] and gw.rx.duplicates == 0
    app.processEvents()
    gtxt, wtxt = gw.log.toPlainText(), win.log.toPlainText()
    for n in range(1, 6):                                      # no event may be lost on either screen
        assert f"step {n} verified" in gtxt and f"step {n} verified" in wtxt
    assert s.telemetry_stats()["bytes_sent"] < s.ref_video_bytes / 5     # events are far smaller than video
    win.close(); gw.close()


def test_station_works_offline_then_syncs_when_link_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "build_backend", lambda n: ScriptedHand())
    vid = write_video(tmp_path / "in.mp4")
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    s = Session(Options(video=vid, backend="mock", detector="none", voice=False, calibration=False,
                        output_dir=str(tmp_path / "o"), telemetry=f"127.0.0.1:{rx.port}"))
    s.link.up = False                                           # link is down for the whole mission
    seen = {}

    def watch(out):
        if s.frames == 150 and "mid" not in seen:               # near the end: nothing has reached the base
            seen["mid"] = (len(rx.messages), s.sender.pending)
    s.on_frame = watch
    s.run()
    assert s.summary()["steps_done"] == 5                       # the station kept working with no link
    assert seen["mid"][0] == 0 and seen["mid"][1] > 5           # base heard nothing, events were queued
    assert (tmp_path / "o" / f"outbox_{s.session_id}.jsonl").exists()
    s.link.up = True                                            # link returns
    assert s.sender.flush(10)
    assert sum(1 for m in rx.messages if m["type"] == "event" and m["kind"] == "COMPLETE") == 5
    assert [m["seq"] for m in rx.messages] == sorted(m["seq"] for m in rx.messages)
    assert rx.gaps == []
    s.close(); rx.close()


def test_report_includes_intensity_chart_and_link_section(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "build_backend", lambda n: ScriptedHand())
    vid = write_video(tmp_path / "in.mp4")
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    s = Session(Options(video=vid, backend="mock", detector="none", voice=False, calibration=False,
                        output_dir=str(tmp_path / "o"), telemetry=f"127.0.0.1:{rx.port}"))
    s.run(); s.sender.flush(5)
    html = Path(s.write_report()).read_text(encoding="utf-8")
    assert "<svg" in html and "Motion intensity" in html and "Station to base link" in html
    assert "not measurements of a real space link" in html
    s.close(); rx.close()
