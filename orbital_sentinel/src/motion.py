"""
Motion heat map and motion intensity.

Pixels that changed between frames are coloured amber to red on top of the
video, and fade out over a short trail, so a moving person shows up as a
bright shape and stillness stays clear. This measures MOVEMENT, not
temperature. A normal camera cannot measure heat.

intensity = share of the image that is moving, scaled so that 25 percent
of the image moving equals 1.0 (clamped to 0..1). The scale is a display
convention and is stated in the UI and report.
"""
from dataclasses import dataclass

import cv2
import numpy as np

FULL_SCALE_FRACTION = 0.25


@dataclass
class MotionResult:
    intensity: float            # 0..1
    heat: np.ndarray            # float32 0..1, small resolution


def _ramp_lut() -> np.ndarray:
    """256x3 BGR colour ramp: amber at low strength, red at mid, warm white at the top."""
    stops = [(0.0, (61, 163, 232)), (0.55, (69, 69, 214)), (1.0, (225, 235, 250))]
    lut = np.zeros((256, 3), np.float32)
    for i in range(256):
        v = i / 255.0
        for (v0, c0), (v1, c1) in zip(stops, stops[1:]):
            if v0 <= v <= v1:
                f = (v - v0) / (v1 - v0)
                lut[i] = [c0[k] + (c1[k] - c0[k]) * f for k in range(3)]
                break
    return lut


_LUT = _ramp_lut()


class MotionHeat:
    def __init__(self, work_width: int = 160, noise_floor: float = 14.0,
                 full_strength: float = 60.0, trail: float = 0.82):
        self.work_width = work_width
        self.noise_floor = noise_floor
        self.full_strength = full_strength
        self.trail = trail
        self.reset()

    def reset(self):
        self._prev = None
        self._acc = None

    def update(self, frame_bgr: np.ndarray) -> MotionResult:
        h, w = frame_bgr.shape[:2]
        ww = self.work_width
        hh = max(1, int(round(h * ww / w)))
        g = cv2.cvtColor(cv2.resize(frame_bgr, (ww, hh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        if self._prev is None or self._prev.shape != g.shape:
            self._prev = g
            self._acc = np.zeros_like(g)
            return MotionResult(0.0, self._acc.copy())
        diff = np.abs(g - self._prev)
        self._prev = 0.5 * self._prev + 0.5 * g
        motion = np.clip((diff - self.noise_floor) / max(1e-6, self.full_strength - self.noise_floor), 0.0, 1.0)
        self._acc = np.maximum(self._acc * self.trail, motion)
        frac = float((motion > 0.15).mean())
        return MotionResult(min(1.0, frac / FULL_SCALE_FRACTION), self._acc.copy())

    @staticmethod
    def render(frame_bgr: np.ndarray, heat: np.ndarray, max_alpha: float = 0.85) -> np.ndarray:
        """Return frame with the heat map blended on top (a new array)."""
        h, w = frame_bgr.shape[:2]
        big = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        big = cv2.GaussianBlur(big, (0, 0), max(1.0, w / 160.0))
        idx = np.clip(big * 255.0, 0, 255).astype(np.uint8)
        colour = _LUT[idx]                                   # h x w x 3 float
        a = (np.clip(big, 0, 1) ** 0.8 * max_alpha)[..., None]
        out = frame_bgr.astype(np.float32) * (1.0 - a) + colour * a
        return np.clip(out, 0, 255).astype(np.uint8)
