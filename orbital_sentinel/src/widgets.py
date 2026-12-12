"""
Custom-painted widgets (QPainter only, no OpenGL, so they run on any laptop):

  Rack3D          a 3D render of the rack mat. Zones are blocks that rise when
                  their step is active, sink and turn green when verified and
                  flash red on an error. The operator's hand is a pin with a
                  motion trail. Drag with the mouse to rotate.
  IntensityGraph  motion intensity over the last minute with step and alert marks.
  StepRail        the protocol as a row of chevrons with a live progress fill.

Rack3D is a render of the 2D rack-relative hand position from the calibration.
It is not a 3D pose estimate.
"""
import math
import time
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme
from .viz3d import Camera, box_faces, ease, face_depth, project, rack_to_world

STATUS_COLOURS = {"pending": "#3a4a66", "active": theme.BLUE, "done": theme.GREEN, "error": theme.RED}
PRIORITY = {"active": 3, "error": 2, "done": 1, "pending": 0}


def _shade(hexcol: str, f: float) -> QtGui.QColor:
    c = QtGui.QColor(hexcol)
    return QtGui.QColor(min(255, int(c.red() * f)), min(255, int(c.green() * f)), min(255, int(c.blue() * f)))


class Rack3D(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self.cam = Camera(yaw=-0.35, pitch=0.62, dist=3.0, focal=1.0)
        self._zones: List[dict] = []          # {rect, steps, h, target, status, label}
        self._hands: List[List[float]] = []   # eased positions
        self._hand_targets: List[Tuple[float, float]] = []
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=28)
        self._calibrated = False
        self._phase = 0.0
        self._drag: Optional[QtCore.QPoint] = None
        self._manual_until = 0.0
        self._base_yaw = -0.35
        self._flash = {}
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    # ------------------------------------------------------------ data in
    def set_protocol(self, steps):
        groups = {}
        for s in steps:
            groups.setdefault(tuple(s.zone), []).append(s.id)
        self._zones = [{"rect": z, "steps": ids, "h": 0.03, "target": 0.03, "status": "pending",
                        "label": "/".join(str(i + 1) for i in ids)} for z, ids in groups.items()]
        self.update()

    def set_state(self, statuses: Sequence[str], hands: Sequence[Tuple[float, float]], calibrated: bool):
        self._calibrated = calibrated
        for z in self._zones:
            sts = [statuses[i] for i in z["steps"] if i < len(statuses)]
            z["status"] = max(sts, key=lambda s: PRIORITY.get(s, 0)) if sts else "pending"
        self._hand_targets = [(min(1.2, max(-0.2, x)), min(1.2, max(-0.2, y))) for x, y in hands]

    # ---------------------------------------------------------- animation
    def _tick(self):
        self._phase += 0.07
        now = time.monotonic()
        for z in self._zones:
            st = z["status"]
            z["target"] = {"pending": 0.05, "active": 0.26 + 0.03 * math.sin(self._phase * 2),
                           "done": 0.02, "error": 0.2 + 0.05 * math.sin(self._phase * 6)}.get(st, 0.03)
            z["h"] = ease(z["h"], z["target"], 0.2)
        # hands follow targets
        while len(self._hands) < len(self._hand_targets):
            self._hands.append(list(self._hand_targets[len(self._hands)]))
        del self._hands[len(self._hand_targets):]
        for h, t in zip(self._hands, self._hand_targets):
            h[0] = ease(h[0], t[0], 0.3); h[1] = ease(h[1], t[1], 0.3)
        if self._hands:
            self._trail.append((self._hands[0][0], self._hands[0][1]))
        elif self._trail:
            self._trail.popleft()
        if now > self._manual_until:
            self.cam.yaw = self._base_yaw + 0.28 * math.sin(self._phase * 0.35)
        self.update()

    # -------------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        self._drag = e.pos()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        d = e.pos() - self._drag
        self._drag = e.pos()
        self._base_yaw += d.x() * 0.01
        self.cam.yaw = self._base_yaw
        self.cam.pitch = min(1.3, max(0.25, self.cam.pitch + d.y() * 0.008))
        self._manual_until = time.monotonic() + 5.0

    def mouseReleaseEvent(self, e):
        self._drag = None

    # -------------------------------------------------------------- paint
    def _pt(self, p, w, h):
        x, y, d = project(p, self.cam, w, h)
        return QtCore.QPointF(x, y), d

    def _poly(self, pts, w, h):
        return QtGui.QPolygonF([self._pt(p, w, h)[0] for p in pts])

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor(theme.PANEL))
        self.cam.cy = 0.52
        # floor
        corners = [rack_to_world(0, 0), rack_to_world(1, 0), rack_to_world(1, 1), rack_to_world(0, 1)]
        ext = 0.06
        floor = [(-0.705 - ext, 0.5 + ext, -0.004), (0.705 + ext, 0.5 + ext, -0.004),
                 (0.705 + ext, -0.5 - ext, -0.004), (-0.705 - ext, -0.5 - ext, -0.004)]
        p.setPen(QtGui.QPen(QtGui.QColor(theme.EDGE), 1.2))
        p.setBrush(QtGui.QColor(theme.FLOOR))
        p.drawPolygon(self._poly(floor, W, H))
        # rack outline (marker centres)
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor("#3c4f72"), 1, QtCore.Qt.DashLine))
        p.drawPolygon(self._poly([(x, y, 0.0) for x, y, _ in corners], W, H))
        # ArUco corner markers
        for i, (cx, cy, _) in enumerate(corners):
            s = 0.045
            sq = [(cx - s, cy - s, 0.0), (cx + s, cy - s, 0.0), (cx + s, cy + s, 0.0), (cx - s, cy + s, 0.0)]
            p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1))
            p.setBrush(QtGui.QColor("#dfe6f2" if self._calibrated else "#7a869e"))
            p.drawPolygon(self._poly(sq, W, H))
        # zone blocks, far to near
        faces = []
        for z in self._zones:
            x, y, w, h = z["rect"]
            x0, y0, _ = rack_to_world(x, y)
            x1, y1, _ = rack_to_world(x + w, y + h)
            lo, hi = min(x0, x1), max(x0, x1)
            ylo, yhi = min(y0, y1), max(y0, y1)
            col = STATUS_COLOURS.get(z["status"], "#3a4a66")
            for name, f in box_faces(lo + 0.01, ylo + 0.01, hi - 0.01, yhi - 0.01, 0.0, max(0.004, z["h"])):
                if name == "back":
                    continue
                faces.append((face_depth(f, self.cam, W, H), name, f, col))
        for _, name, f, col in sorted(faces, key=lambda t: -t[0]):
            k = {"top": 1.0, "front": 0.62, "left": 0.78, "right": 0.7}.get(name, 0.7)
            p.setPen(QtGui.QPen(_shade(col, 0.55), 1))
            p.setBrush(_shade(col, k))
            p.drawPolygon(self._poly(f, W, H))
        # zone labels
        f = p.font(); f.setPointSizeF(9); f.setBold(True); p.setFont(f)
        for z in self._zones:
            x, y, w, h = z["rect"]
            cx, cy, _ = rack_to_world(x + w / 2, y + h / 2)
            pt, _ = self._pt((cx, cy, z["h"] + 0.02), W, H)
            p.setPen(QtGui.QColor(theme.TEXT))
            p.drawText(QtCore.QRectF(pt.x() - 40, pt.y() - 10, 80, 20), QtCore.Qt.AlignCenter, "STEP " + z["label"])
        # hand trail on the floor and pins
        if len(self._trail) > 1:
            pts = list(self._trail)
            for i in range(1, len(pts)):
                a = self._pt(rack_to_world(*pts[i - 1], 0.004), W, H)[0]
                b = self._pt(rack_to_world(*pts[i], 0.004), W, H)[0]
                c = QtGui.QColor(theme.AMBER); c.setAlphaF(i / len(pts) * 0.8)
                p.setPen(QtGui.QPen(c, 2.5)); p.drawLine(a, b)
        for hx, hy in self._hands:
            base, _ = self._pt(rack_to_world(hx, hy, 0.0), W, H)
            top, _ = self._pt(rack_to_world(hx, hy, 0.45), W, H)
            p.setPen(QtGui.QPen(QtGui.QColor(theme.AMBER), 2)); p.drawLine(base, top)
            p.setBrush(QtGui.QColor(theme.AMBER)); p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1))
            p.drawEllipse(top, 7, 7)
            p.setBrush(QtCore.Qt.NoBrush); p.setPen(QtGui.QPen(QtGui.QColor(theme.AMBER), 1.5))
            p.drawEllipse(base, 9, 4)
        # captions
        f = p.font(); f.setPointSizeF(8.5); f.setBold(True); p.setFont(f)
        p.setPen(QtGui.QColor(theme.MUTED))
        p.drawText(12, 20, "RACK VIEW")
        f.setBold(False); p.setFont(f)
        p.drawText(12, H - 10, "3D render of the 2D rack position. Drag to rotate."
                   + ("" if self._calibrated else "  Markers not seen: camera space."))
        p.end()


class IntensityGraph(QtWidgets.QWidget):
    def __init__(self, window_s: float = 60.0, parent=None):
        super().__init__(parent)
        self.window = window_s
        self.points: Deque[Tuple[float, float]] = deque(maxlen=2000)
        self.markers: List[Tuple[float, str, str]] = []
        self.setMinimumHeight(110)

    def clear(self):
        self.points.clear(); self.markers.clear(); self.update()

    def add_point(self, t: float, v: float):
        self.points.append((t, max(0.0, min(1.0, v)))); self.update()

    def add_marker(self, t: float, kind: str, label: str):
        self.markers.append((t, kind, label)); self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor(theme.PANEL))
        l, r, t_, b = 40, 12, 24, 20
        w, h = W - l - r, H - t_ - b
        f = p.font(); f.setPointSizeF(8.5); f.setBold(True); p.setFont(f)
        p.setPen(QtGui.QColor(theme.MUTED)); p.drawText(12, 16, "MOTION INTENSITY, LAST MINUTE")
        f.setBold(False); p.setFont(f)
        now = self.points[-1][0] if self.points else self.window
        t0 = max(0.0, now - self.window)
        X = lambda t: l + w * (t - t0) / self.window
        Y = lambda v: t_ + h * (1 - v)
        p.setPen(QtGui.QPen(QtGui.QColor(theme.EDGE), 1)); p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(l, t_, w, h)
        for g in (0.25, 0.5, 0.75):
            p.setPen(QtGui.QPen(QtGui.QColor("#26344f"), 1)); p.drawLine(l, int(Y(g)), l + w, int(Y(g)))
        p.setPen(QtGui.QColor(theme.MUTED))
        for g, lab in ((0, "0"), (0.5, "0.5"), (1, "1")):
            p.drawText(QtCore.QRectF(0, Y(g) - 8, l - 6, 16), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, lab)
        pts = [(t, v) for t, v in self.points if t >= t0]
        if len(pts) > 1:
            poly = QtGui.QPolygonF([QtCore.QPointF(X(pts[0][0]), Y(0))] +
                                   [QtCore.QPointF(X(t), Y(v)) for t, v in pts] +
                                   [QtCore.QPointF(X(pts[-1][0]), Y(0))])
            c = QtGui.QColor(theme.AMBER); c.setAlphaF(0.25)
            p.setPen(QtCore.Qt.NoPen); p.setBrush(c); p.drawPolygon(poly)
            p.setBrush(QtCore.Qt.NoBrush); p.setPen(QtGui.QPen(QtGui.QColor(theme.AMBER), 2))
            p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(X(t), Y(v)) for t, v in pts]))
            p.setPen(QtGui.QColor(theme.TEXT))
            p.drawText(QtCore.QRectF(l, 4, w, 16), QtCore.Qt.AlignRight, f"now {pts[-1][1]:.2f}")
        for t, kind, label in self.markers:
            if t < t0:
                continue
            col = QtGui.QColor(theme.GREEN if kind == "ok" else theme.RED)
            p.setPen(QtGui.QPen(col, 1.5, QtCore.Qt.DashLine)); p.drawLine(int(X(t)), t_, int(X(t)), t_ + h)
            p.setPen(col); p.drawText(int(X(t)) + 3, t_ + 12, label)
        p.end()


class StepRail(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.labels: List[str] = []
        self.statuses: List[str] = []
        self.progress = 0.0
        self.setMinimumHeight(64)

    def set_protocol(self, labels: Sequence[str]):
        self.labels = list(labels); self.statuses = ["pending"] * len(labels)
        if self.statuses:
            self.statuses[0] = "active"
        self.update()

    def set_state(self, statuses: Sequence[str], progress: float):
        self.statuses = list(statuses); self.progress = progress; self.update()

    def paintEvent(self, ev):
        n = len(self.labels)
        if not n:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        W, H = self.width(), self.height()
        tip = 14; gap = 4
        cw = (W - tip) / n
        f = p.font(); f.setPointSizeF(9); p.setFont(f)
        fm = QtGui.QFontMetrics(f)
        for i, (lab, st) in enumerate(zip(self.labels, self.statuses)):
            x0 = i * cw
            shape = QtGui.QPolygonF([QtCore.QPointF(x0, 4), QtCore.QPointF(x0 + cw - gap, 4),
                                     QtCore.QPointF(x0 + cw - gap + tip, H / 2), QtCore.QPointF(x0 + cw - gap, H - 4),
                                     QtCore.QPointF(x0, H - 4), QtCore.QPointF(x0 + tip, H / 2)])
            col = STATUS_COLOURS.get(st, "#3a4a66")
            p.setPen(QtGui.QPen(_shade(col, 0.8), 1))
            p.setBrush(_shade(col, 0.45 if st != "pending" else 1.0))
            p.drawPolygon(shape)
            if st == "active" and self.progress > 0:
                p.save(); p.setClipPath(self._path(shape))
                fill = QtGui.QColor(col); fill.setAlphaF(0.85)
                p.setPen(QtCore.Qt.NoPen); p.setBrush(fill)
                p.drawRect(QtCore.QRectF(x0, H - 10, (cw + tip) * self.progress, 6))
                p.restore()
            p.setPen(QtGui.QColor(theme.TEXT))
            txt = f"{i + 1}  " + lab
            tw = cw - tip - 12
            p.drawText(QtCore.QRectF(x0 + tip + 2, 4, tw, H - 18), QtCore.Qt.AlignVCenter | QtCore.Qt.TextWordWrap,
                       fm.elidedText(txt, QtCore.Qt.ElideRight, int(tw * 2)))
        p.end()

    @staticmethod
    def _path(poly):
        path = QtGui.QPainterPath(); path.addPolygon(poly); return path
