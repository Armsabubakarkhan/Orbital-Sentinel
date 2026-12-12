"""
Station window (PyQt5). Capture and analysis run in a worker thread, so the
window stays responsive; the GUI only shows what the Pipeline decided.

Layout: header with live status chips, the next-step banner and step rail,
the video (with optional motion heat overlay) over the motion intensity
graph, and on the right the 3D rack view, the simulated link controls and
the event log.
"""
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme
from .pipeline import FrameOutput
from .session import Options, Session
from .telemetry import DEFAULT_PORT, parse_target
from .widgets import IntensityGraph, Rack3D, StepRail

TEXT, MUTED, BLUE, GREEN, AMBER, RED = theme.TEXT, theme.MUTED, theme.BLUE, theme.GREEN, theme.AMBER, theme.RED


def _panel() -> QtWidgets.QFrame:
    f = QtWidgets.QFrame(); f.setObjectName("panel"); return f


def _h(text: str) -> QtWidgets.QLabel:
    l = QtWidgets.QLabel(text.upper()); l.setObjectName("h"); return l


class Worker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    voice_text = QtCore.pyqtSignal(str)
    spoken = QtCore.pyqtSignal(str, float, bool)
    finished_ok = QtCore.pyqtSignal(dict)

    def __init__(self, opt: Options):
        super().__init__()
        self.opt = opt
        self.session: Optional[Session] = None
        self._last_emit = 0.0
        self._events = []

    def run(self):
        try:
            self.session = Session(self.opt, on_frame=self._on_frame,
                                   on_voice_text=self.voice_text.emit,
                                   on_spoken=lambda t, ms, a: self.spoken.emit(t, ms, a))
            summary = self.session.run()
            self.finished_ok.emit(summary)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")

    def _on_frame(self, out: FrameOutput):
        # frames may be skipped for the display, but events must never be lost
        self._events.extend(out.events)
        now = time.monotonic()
        if now - self._last_emit < 1 / 30:
            return
        self._last_emit = now
        out.events, self._events = self._events, []
        self.frame_ready.emit(out)

    def stop(self):
        if self.session:
            self.session.stop()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, opt: Options):
        super().__init__()
        self.opt = opt
        self.worker: Optional[Worker] = None
        self.ground = None
        self._cfg = None
        self._last_graph = -1.0
        self.pace_replay = True
        self.setWindowTitle("Orbital Sentinel  |  Station")
        self.resize(1480, 880)
        root = QtWidgets.QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        g = QtWidgets.QGridLayout(root); g.setContentsMargins(14, 12, 14, 12); g.setSpacing(10)
        g.setColumnStretch(0, 5); g.setColumnStretch(1, 3)

        # header with chips
        head = _panel(); hl = QtWidgets.QHBoxLayout(head); hl.setContentsMargins(14, 8, 14, 8)
        brand = QtWidgets.QLabel("ORBITAL SENTINEL"); brand.setObjectName("brand"); hl.addWidget(brand)
        self.exp_lbl = QtWidgets.QLabel(""); self.exp_lbl.setStyleSheet(f"color:{MUTED};"); hl.addWidget(self.exp_lbl)
        hl.addStretch(1)
        self.chip = {}
        for k in ("Mode", "FPS", "Hands", "Detector", "Markers", "Motion", "Link"):
            box = QtWidgets.QVBoxLayout(); box.setSpacing(0)
            box.addWidget(_h(k)); v = QtWidgets.QLabel("-"); v.setStyleSheet("font-weight:600;"); box.addWidget(v)
            hl.addSpacing(14); hl.addLayout(box); self.chip[k] = v
        g.addWidget(head, 0, 0, 1, 2)

        # banner + rail
        ban = _panel(); bl = QtWidgets.QVBoxLayout(ban); bl.setContentsMargins(16, 8, 16, 10)
        bl.addWidget(_h("Next step"))
        self.next_lbl = QtWidgets.QLabel("Press Start to begin"); self.next_lbl.setStyleSheet("font-size:24px;font-weight:600;")
        bl.addWidget(self.next_lbl)
        self.dwell = QtWidgets.QProgressBar(); self.dwell.setRange(0, 100); self.dwell.setTextVisible(False)
        bl.addWidget(self.dwell)
        self.rail = StepRail(); bl.addWidget(self.rail)
        g.addWidget(ban, 1, 0, 1, 2)

        # left: video + graph
        left = QtWidgets.QVBoxLayout(); left.setSpacing(10)
        vp = _panel(); vl = QtWidgets.QVBoxLayout(vp); vl.setContentsMargins(6, 6, 6, 6)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(_h("Live view")); top.addStretch(1)
        self.btn_heat = QtWidgets.QPushButton("Motion heat"); self.btn_heat.setCheckable(True)
        self.btn_heat.setChecked(opt.heat); top.addWidget(self.btn_heat)
        vl.addLayout(top)
        self.video = QtWidgets.QLabel("Camera feed appears here"); self.video.setAlignment(QtCore.Qt.AlignCenter)
        self.video.setMinimumSize(520, 300)
        self.video.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.video.setStyleSheet(f"color:{MUTED};")
        vl.addWidget(self.video, 1)
        left.addWidget(vp, 3)
        gp = _panel(); gl = QtWidgets.QVBoxLayout(gp); gl.setContentsMargins(0, 0, 0, 0)
        self.graph = IntensityGraph(); gl.addWidget(self.graph)
        left.addWidget(gp, 1)
        g.addLayout(left, 2, 0)

        # right: 3D + link + log
        right = QtWidgets.QVBoxLayout(); right.setSpacing(10)
        rp = _panel(); rl = QtWidgets.QVBoxLayout(rp); rl.setContentsMargins(0, 0, 0, 0)
        self.rack = Rack3D(); rl.addWidget(self.rack)
        right.addWidget(rp, 3)
        lk = _panel(); lkl = QtWidgets.QGridLayout(lk); lkl.setContentsMargins(12, 8, 12, 8)
        lkl.addWidget(_h("Link to base station (simulated settings)"), 0, 0, 1, 4)
        self.chk_up = QtWidgets.QCheckBox("Link up"); self.chk_up.setChecked(True); lkl.addWidget(self.chk_up, 1, 0)
        lkl.addWidget(QtWidgets.QLabel("Delay ms"), 1, 1)
        self.spin_delay = QtWidgets.QSpinBox(); self.spin_delay.setRange(0, 10000); self.spin_delay.setSingleStep(100)
        self.spin_delay.setValue(int(opt.link_delay_ms)); lkl.addWidget(self.spin_delay, 1, 2)
        lkl.addWidget(QtWidgets.QLabel("Limit kbit/s"), 2, 1)
        self.spin_kbps = QtWidgets.QSpinBox(); self.spin_kbps.setRange(0, 100000); self.spin_kbps.setSpecialValueText("none")
        self.spin_kbps.setValue(int(opt.link_kbps)); lkl.addWidget(self.spin_kbps, 2, 2)
        self.link_lbl = QtWidgets.QLabel("telemetry off"); self.link_lbl.setStyleSheet(f"color:{MUTED};")
        self.link_lbl.setWordWrap(True); lkl.addWidget(self.link_lbl, 3, 0, 1, 4)
        right.addWidget(lk)
        lp = _panel(); ll = QtWidgets.QVBoxLayout(lp); ll.setContentsMargins(10, 8, 10, 8)
        ll.addWidget(_h("Event log"))
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(500)
        ll.addWidget(self.log)
        right.addWidget(lp, 2)
        g.addLayout(right, 2, 1)

        # buttons
        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(8)
        self.btn_start = QtWidgets.QPushButton("Start"); self.btn_start.setObjectName("primary")
        self.btn_video = QtWidgets.QPushButton("Replay video")
        self.btn_reset = QtWidgets.QPushButton("Reset sequence")
        self.btn_mute = QtWidgets.QPushButton("Mute voice"); self.btn_mute.setCheckable(True)
        self.btn_ok = QtWidgets.QPushButton("Confirm step (manual)")
        self.btn_err = QtWidgets.QPushButton("Flag error (manual)")
        self.btn_report = QtWidgets.QPushButton("Export report")
        self.btn_ground = QtWidgets.QPushButton("Open base station view")
        self.btn_folder = QtWidgets.QPushButton("Output folder")
        for b in (self.btn_start, self.btn_video, self.btn_reset, self.btn_mute, self.btn_ok, self.btn_err,
                  self.btn_report, self.btn_ground, self.btn_folder):
            bar.addWidget(b)
        bar.addStretch(1)
        g.addLayout(bar, 3, 0, 1, 2)
        g.setRowStretch(2, 1)

        self.btn_start.clicked.connect(self.toggle)
        self.btn_video.clicked.connect(self.pick_video)
        self.btn_reset.clicked.connect(lambda: self._cmd("reset"))
        self.btn_ok.clicked.connect(lambda: self._cmd("complete"))
        self.btn_err.clicked.connect(lambda: self._cmd("error"))
        self.btn_mute.toggled.connect(self._mute)
        self.btn_report.clicked.connect(self.export_report)
        self.btn_ground.clicked.connect(self.open_ground)
        self.btn_folder.clicked.connect(self.open_folder)
        self.btn_heat.toggled.connect(self._heat)
        self.chk_up.toggled.connect(self._link_changed)
        self.spin_delay.valueChanged.connect(self._link_changed)
        self.spin_kbps.valueChanged.connect(self._link_changed)
        self._set_running(False)
        self.chip["Mode"].setText("idle")
        self._load_protocol()
        self._timer = QtCore.QTimer(self); self._timer.timeout.connect(self._refresh_link); self._timer.start(500)

    # ----------------------------------------------------------- helpers
    def _load_protocol(self):
        from .config import load_protocol
        try:
            self._cfg = load_protocol(self.opt.protocol)
        except Exception as e:
            self.next_lbl.setText("Protocol file problem"); self.logline(f"protocol error: {e}", RED); return
        self.exp_lbl.setText(f"{self._cfg.experiment_id}  {self._cfg.name}")
        self.rail.set_protocol([s.label for s in self._cfg.steps])
        self.rack.set_protocol(self._cfg.steps)
        self.rack.set_state(["active"] + ["pending"] * (len(self._cfg.steps) - 1), [], False)

    def logline(self, text: str, color: str = TEXT):
        ts = time.strftime("%H:%M:%S")
        self.log.appendHtml(f'<span style="color:{MUTED}">{ts}</span> <span style="color:{color}">{text}</span>')

    def _set_running(self, running: bool):
        self.btn_start.setText("Stop" if running else "Start")
        self.btn_start.setObjectName("stop" if running else "primary")
        self.btn_start.style().unpolish(self.btn_start); self.btn_start.style().polish(self.btn_start)
        for b in (self.btn_reset, self.btn_ok, self.btn_err):
            b.setEnabled(running)
        self.btn_video.setEnabled(not running)

    # ----------------------------------------------------------- actions
    def pick_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a recorded video", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.opt.video = path
            self.start()

    def toggle(self):
        if self.worker and self.worker.isRunning():
            self.stop()
        else:
            self.opt.video = None if self.sender() is self.btn_start else self.opt.video
            self.start()

    def start(self):
        self.log.clear(); self.graph.clear()
        self.chip["Mode"].setText("starting")
        self.next_lbl.setText("Starting camera and models...")
        self.opt.heat = self.btn_heat.isChecked()
        self.opt.pace = bool(self.opt.video) and self.pace_replay
        self.opt.link_delay_ms = self.spin_delay.value(); self.opt.link_kbps = self.spin_kbps.value()
        self.worker = Worker(self.opt)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.failed.connect(self.on_failed)
        self.worker.voice_text.connect(lambda t: self.logline("voice (text fallback): " + t, AMBER))
        self.worker.spoken.connect(lambda t, ms, a: self.logline(f"voice: {t}  [{ms:.0f} ms dispatch]", MUTED))
        self.worker.finished_ok.connect(self.on_finished)
        self.worker.start()
        self._set_running(True)

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker.wait(8000)
        self._set_running(False)
        self.chip["Mode"].setText("stopped")

    def _cmd(self, c: str):
        if self.worker and self.worker.session:
            self.worker.session.pipeline.request(c)

    def _mute(self, on: bool):
        if self.worker and self.worker.session:
            self.worker.session.voice.enabled = not on
        self.btn_mute.setText("Unmute voice" if on else "Mute voice")

    def _heat(self, on: bool):
        self.opt.heat = on
        if self.worker and self.worker.session:
            self.worker.session.pipeline.show_heat = on

    def _link_changed(self, *_):
        up, dl, kb = self.chk_up.isChecked(), self.spin_delay.value(), self.spin_kbps.value()
        self.opt.link_delay_ms, self.opt.link_kbps = dl, kb
        if self.worker and self.worker.session:
            lk = self.worker.session.link
            lk.up, lk.delay_ms, lk.kbps = up, dl, kb
        if not up:
            self.logline("link switched off (simulated): messages are queued on board", AMBER)

    def _refresh_link(self):
        s = self.worker.session if self.worker else None
        if s is None or s.sender is None:
            self.chip["Link"].setText("off" if s is not None else "-")
            self.link_lbl.setText("Telemetry is off. Start with --telemetry host:port to send to a base station laptop.")
            return
        st = s.sender.stats()
        ref = s.ref_video_bytes
        self.chip["Link"].setText(st["state"])
        self.chip["Link"].setStyleSheet(f"font-weight:600;color:{GREEN if st['state'] == 'connected' else AMBER};")
        self.link_lbl.setText(f"to {s.sender.host}:{s.sender.port}   queued {st['pending']}   acknowledged {st['acked']}   "
                              f"sent {st['bytes_sent']} bytes   (low-profile video of this session: {ref} bytes)")

    def export_report(self):
        if not (self.worker and self.worker.session):
            self.logline("Nothing to export yet: run a session first.", AMBER); return
        p = self.worker.session.write_report()
        self.logline(f"report written: {p}", GREEN)

    def open_ground(self):
        from .ground import GroundWindow
        if self.ground is not None and self.ground.isVisible():
            self.ground.raise_(); return
        host, port = parse_target(self.opt.telemetry or f"127.0.0.1:{DEFAULT_PORT}")
        try:
            self.ground = GroundWindow(port=port, log_dir=self.opt.output_dir)
        except OSError as e:
            self.logline(f"could not open the base station view on port {port}: {e}", RED); return
        self.ground.show()
        self.logline(f"base station view listening on port {port}", GREEN)

    def open_folder(self):
        d = str(Path(self.opt.output_dir)); Path(d).mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(d)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", d])
        else:
            subprocess.Popen(["xdg-open", d])

    # ----------------------------------------------------------- events
    def on_failed(self, msg: str):
        self._set_running(False)
        self.chip["Mode"].setText("error"); self.next_lbl.setText("Could not start")
        self.logline(msg, RED)
        QtWidgets.QMessageBox.warning(self, "Orbital Sentinel", msg + "\n\nRun:  python main.py --selfcheck")

    def on_finished(self, summary: dict):
        self._set_running(False)
        self.chip["Mode"].setText("finished")
        self.logline(f"session ended: {summary['steps_done']}/{summary['total_steps']} steps, log {summary['log']}", MUTED)

    def on_frame(self, out: FrameOutput):
        s = self.worker.session if self.worker else None
        if s is None:
            return
        img = cv2.cvtColor(out.frame, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        qi = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self.video.setPixmap(QtGui.QPixmap.fromImage(qi).scaled(self.video.size(), QtCore.Qt.KeepAspectRatio,
                                                                QtCore.Qt.SmoothTransformation))
        m = s.pipeline.matcher
        statuses = [m.status[st.id].value for st in self._cfg.steps]
        self.next_lbl.setText("All steps verified" if m.finished else m.next_prompt())
        self.dwell.setValue(int(out.dwell_progress * 100))
        self.rail.set_state(statuses, out.dwell_progress)
        self.rack.set_state(statuses, [v.point_norm for v in out.hands], out.calibrated)
        t = s._rel()
        if t - self._last_graph >= 0.5:
            self._last_graph = t
            self.graph.add_point(t, out.motion)
        self.chip["Mode"].setText("replay" if self.opt.video else "live camera")
        self.chip["FPS"].setText(f"{out.stats.get('fps', 0):.1f}")
        self.chip["Hands"].setText(f"{out.stats.get('pose_ms', 0):.0f} ms")
        self.chip["Detector"].setText("off" if s.detector.name == "none" else f"{out.stats.get('detect_ms', 0):.0f} ms")
        self.chip["Markers"].setText("locked" if out.calibrated else "not seen")
        self.chip["Markers"].setStyleSheet(f"font-weight:600;color:{GREEN if out.calibrated else AMBER};")
        self.chip["Motion"].setText(f"{out.motion:.2f}")
        for e in out.events:
            step = self._cfg.steps[e.step_index].label if e.step_index < len(self._cfg.steps) else ""
            tag = "manual" if e.mode == "manual" else "auto"
            if e.kind == "COMPLETE":
                self.graph.add_marker(t, "ok", str(e.step_index + 1))
                self.logline(f"step {e.step_index + 1} verified ({tag}): {step}", GREEN)
            else:
                self.graph.add_marker(t, "err", "!")
                self.logline(f"ALERT ({tag}) {e.error_type}: {e.detail}", RED)

    def closeEvent(self, ev):
        if self.worker and self.worker.isRunning():
            self.worker.stop(); self.worker.wait(8000)
        if self.ground is not None:
            self.ground.close()
        ev.accept()


def run_gui(opt: Options) -> int:
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(theme.QSS)
    w = MainWindow(opt)
    w.show()
    return app.exec_()
