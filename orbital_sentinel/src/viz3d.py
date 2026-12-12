"""
Small perspective-projection maths for the 3D rack view. Pure Python and
NumPy (no OpenGL), so it runs on any laptop and is unit tested.

World: X to the right, Y away from the viewer, Z up. The rack mat is a
rectangle centred on the origin. Rack space (0..1, 0..1) from the
calibration maps onto it. The view is a 3D RENDER of the 2D rack-relative
hand position; it is not a 3D pose estimate.
"""
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

RACK_W = 1.41          # A4 landscape ratio
RACK_D = 1.0


@dataclass
class Camera:
    yaw: float = 0.0           # radians, rotation about Z
    pitch: float = 0.85        # radians, camera elevation above the floor
    dist: float = 3.2
    focal: float = 1.0         # in units of the viewport's shorter side
    cx: float = 0.5            # viewport centre, fraction of width
    cy: float = 0.5


def rack_to_world(u: float, v: float, z: float = 0.0) -> Tuple[float, float, float]:
    return ((u - 0.5) * RACK_W, (0.5 - v) * RACK_D, z)


def project(p: Sequence[float], cam: Camera, width: float, height: float) -> Tuple[float, float, float]:
    """World point to (screen x, screen y, depth). Larger depth = farther away."""
    x, y, z = p
    cyaw, syaw = math.cos(cam.yaw), math.sin(cam.yaw)
    x1, y1 = x * cyaw - y * syaw, x * syaw + y * cyaw
    cp, sp = math.cos(cam.pitch), math.sin(cam.pitch)
    # tilt: camera looks down; forward axis in the rotated frame
    # pitch = camera elevation above the floor (0 = level, pi/2 = straight down)
    yc = y1 * cp - z * sp          # distance along the view direction (far = larger)
    zc = y1 * sp + z * cp          # screen-up component
    depth = cam.dist + yc
    depth = max(depth, 1e-3)
    s = cam.focal * min(width / 1.9, height / 1.5) / depth * cam.dist
    return (cam.cx * width + x1 * s, cam.cy * height - zc * s, depth)


def box_faces(x0: float, y0: float, x1: float, y1: float, z0: float, z1: float):
    """Faces of an axis-aligned box as (name, [4 corners]). Includes top and 4 sides."""
    a = (x0, y0, z0); b = (x1, y0, z0); c = (x1, y1, z0); d = (x0, y1, z0)
    e = (x0, y0, z1); f = (x1, y0, z1); g = (x1, y1, z1); h = (x0, y1, z1)
    return [("top", [e, f, g, h]), ("front", [d, c, g, h]), ("back", [a, b, f, e]),
            ("left", [a, d, h, e]), ("right", [b, c, g, f])]


def face_depth(face: List[Tuple[float, float, float]], cam: Camera, w: float, h: float) -> float:
    return float(np.mean([project(p, cam, w, h)[2] for p in face]))


def ease(current: float, target: float, rate: float = 0.18) -> float:
    return current + (target - current) * rate
