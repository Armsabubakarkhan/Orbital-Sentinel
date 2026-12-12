"""
Base station window: receives the station's telemetry and shows it live.
It never sees the video. It shows the protocol steps turning green, alerts,
the hand position in the 3D rack view and the motion intensity graph, all
rebuilt from small JSON messages. It also writes what it received to a log.
"""
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from PyQt5 import QtCore, QtWidgets

from . import theme
from .telemetry import DEFAULT_PORT, TelemetryReceiver
from .widgets import IntensityGraph, Rack3D, StepRail

TEXT, MUTED, GREEN, AMBER, RED = theme.TEXT, theme.MUTED, theme.GREEN, theme.AMBER, theme.RED


def _panel():
    f = QtWidgets.QFrame(); f.setObjectName("panel"); return f


def _h(t):
    l = QtWidgets.QLabel(t.upper()); l.setObjectName("h"); return l


class GroundWindow(QtWidgets.QMainWindow):
    message = QtCore.pyqtSignal(dict)

    def __init__(self, port: int = DEFAULT_PORT, log_dir: str = "output", host: str = "0.0.0.0"):
        super().__init__()
        self.setWindowTitle("Orbital Sentinel  |  Base station")
        self.resize(1280, 780)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.rx = TelemetryReceiver(port=port, host=host, on_message=self.message.emit,
                                    log_path=str(Path(log_dir) / f"ground_{stamp}.jsonl"))
        self.message.connect(self._on_message)
        self._steps = []
        self._status = []
        root = QtWidgets.QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        g = QtWidgets.QGridLayout(root); g.setContentsMargins(14, 12, 14, 12); g.setSpacing(10)
        g.setColumnStretch(0, 3); g.setColumnStretch(1, 2)
        head = _panel(); hl = QtWidgets.QHBoxLayout(head); hl.setContentsMargins(14, 8, 14, 8)
        b = QtWidgets.QLabel("ORBITAL SENTINEL  |  BASE STATION"); b.setObjectName("brand"); hl.addWidget(b)
        self.title = QtWidgets.QLabel("waiting for the station"); self.title.setStyleSheet(f"color:{MUTED};"); hl.addWidget(self.title)
        hl.addStretch(1)
        self.chip = {}
        for k in ("Link", "Messages", "Received", "Gaps", "Duplicates"):
            box = QtWidgets.QVBoxLayout(); box.setSpacing(0); box.addWidget(_h(k))
            v = QtWidgets.QLabel("-"); v.setStyleSheet("font-weight:600;"); box.addWidget(v)
            hl.addSpacing(14); hl.addLayout(box); self.chip[k] = v
        g.addWidget(head, 0, 0, 1, 2)
        rp = _panel(); rl = QtWidgets.QVBoxLayout(rp); rl.setContentsMargins(14, 8, 14, 10)
        rl.addWidget(_h("Protocol progress")); self.rail = StepRail(); rl.addWidget(self.rail)
        g.addWidget(rp, 1, 0, 1, 2)
        gp = _panel(); gl = QtWidgets.QVBoxLayout(gp); gl.setContentsMargins(0, 0, 0, 0)
        self.rack = Rack3D(); gl.addWidget(self.rack)
        g.addWidget(gp, 2, 0)
        right = QtWidgets.QVBoxLayout(); right.setSpacing(10)
        ip = _panel(); il = QtWidgets.QVBoxLayout(ip); il.setContentsMargins(0, 0, 0, 0)
        self.graph = IntensityGraph(); il.addWidget(self.graph); right.addWidget(ip, 1)
        lp = _panel(); ll = QtWidgets.QVBoxLayout(lp); ll.setContentsMargins(10, 8, 10, 8)
        ll.addWidget(_h("Messages from the station"))
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(800)
        ll.addWidget(self.log); right.addWidget(lp, 2)
        g.addLayout(right, 2, 1)
        note = QtWidgets.QLabel(f"Listening on port {self.rx.port}. Only small JSON messages arrive here, never video.")
        note.setStyleSheet(f"color:{MUTED};"); g.addWidget(note, 3, 0, 1, 2)
        g.setRowStretch(2, 1)
        self._t = QtCore.QTimer(self); self._t.timeout.connect(self._refresh); self._t.start(500)

    def logline(self, text, color=TEXT):
        self.log.appendHtml(f'<span style="color:{MUTED}">{time.strftime("%H:%M:%S")}</span> <span style="color:{color}">{text}</span>')

    def _refresh(self):
        age = time.monotonic() - self.rx.last_rx if self.rx.last_rx else None
        link = "no data yet" if age is None else ("receiving" if age < 3 else f"silent {age:.0f} s")
        self.chip["Link"].setText(link)
        self.chip["Link"].setStyleSheet(f"font-weight:600;color:{GREEN if link == 'receiving' else AMBER};")
        self.chip["Messages"].setText(str(len(self.rx.messages)))
        self.chip["Received"].setText(f"{self.rx.bytes_received} B")
        self.chip["Gaps"].setText(str(len(self.rx.gaps)))
        self.chip["Duplicates"].setText(str(self.rx.duplicates))

    def _on_message(self, m: Dict):
        t = m.get("type")
        if t == "hello":
            self._steps = m.get("steps", [])
            self.title.setText(f"{m.get('experiment', '')}  {m.get('name', '')}  from {m.get('source', '')}")
            self.rail.set_protocol([s["label"] for s in self._steps])

            class _S:  # minimal step objects for the 3D view
                def __init__(s, d): s.id, s.zone = d["id"], d["zone"]
            self.rack.set_protocol([_S(s) for s in self._steps])
            self._status = ["active"] + ["pending"] * (len(self._steps) - 1)
            self.graph.clear()
            self.logline("station connected: protocol received", GREEN)
        elif t == "tick":
            self._status = m.get("status", self._status)
            self.rail.set_state(self._status, 0.0)
            self.rack.set_state(self._status, [tuple(h) for h in m.get("hands", [])], bool(m.get("calibrated")))
            self.graph.add_point(float(m.get("t", 0)), float(m.get("intensity", 0)))
        elif t == "event":
            step = int(m.get("step", 0))
            label = self._steps[step]["label"] if 0 <= step < len(self._steps) else ""
            tag = m.get("mode", "auto")
            if m.get("kind") == "COMPLETE":
                self.graph.add_marker(float(m.get("t", 0)), "ok", str(step + 1))
                self.logline(f"step {step + 1} verified ({tag}): {label}", GREEN)
            else:
                self.graph.add_marker(float(m.get("t", 0)), "err", "!")
                self.logline(f"ALERT ({tag}) {m.get('error_type', '')}: {m.get('detail', '')}", RED)
        elif t == "complete":
            self.logline("experiment complete: all steps verified", GREEN)
        elif t == "bye":
            self.logline(f"station ended the session after {m.get('frames', 0)} frames", MUTED)

    def closeEvent(self, ev):
        self.rx.close(); ev.accept()


def run_ground(port: int, log_dir: str) -> int:
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(theme.QSS)
    w = GroundWindow(port=port, log_dir=log_dir)
    w.show()
    return app.exec_()
