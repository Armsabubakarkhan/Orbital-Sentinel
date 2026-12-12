#!/usr/bin/env python3
"""
Generates the printable rack mat: four ArUco markers (ids 0..3, DICT_4X4_50)
whose CENTRES are the corners of the rack space, plus labelled step zones
drawn from the protocol file. Print on A4 landscape at 100 percent scale
(no "fit to page"), then lay it flat in the camera view.

    python tools/make_rack_mat.py            -> tools/rack_mat_A4.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_protocol

DPI = 300
W, H = 3508, 2480                       # A4 landscape at 300 dpi
MARKER = 360                            # px, about 3 cm
INK = (60, 40, 25)
LIGHT = (236, 228, 218)
ZONE = (176, 110, 40)


def build(protocol_path: str) -> np.ndarray:
    cfg = load_protocol(protocol_path)
    img = np.full((H, W, 3), 250, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # rack rectangle = marker centres
    m = MARKER // 2 + 90
    x0, y0, x1, y1 = m, m, W - m, H - m
    rw, rh = x1 - x0, y1 - y0
    names = {}
    for s in cfg.steps:
        names.setdefault(tuple(s.zone), []).append(s)
    for zone, steps in names.items():
        zx, zy, zw, zh = zone
        a = (int(x0 + zx * rw), int(y0 + zy * rh)); b = (int(x0 + (zx + zw) * rw), int(y0 + (zy + zh) * rh))
        cv2.rectangle(img, a, b, LIGHT, -1)
        cv2.rectangle(img, a, b, ZONE, 6)
        label = "  /  ".join(f"STEP {s.id + 1}" for s in steps)
        cv2.putText(img, label, (a[0] + 30, a[1] + 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, ZONE, 4, cv2.LINE_AA)
        for i, s in enumerate(steps):
            cv2.putText(img, s.label, (a[0] + 30, a[1] + 150 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2, cv2.LINE_AA)
            tool = cfg.tools[s.tool].display
            cv2.putText(img, "tool: " + tool, (a[0] + 30, a[1] + 150 + 60 * len(steps) + 60 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, INK, 2, cv2.LINE_AA)
    for mid, (cx, cy) in {0: (x0, y0), 1: (x1, y0), 2: (x1, y1), 3: (x0, y1)}.items():
        mk = cv2.aruco.generateImageMarker(d, mid, MARKER)
        pad = np.full((MARKER + 40, MARKER + 40), 255, np.uint8)
        pad[20:-20, 20:-20] = mk
        px, py = cx - pad.shape[1] // 2, cy - pad.shape[0] // 2
        img[py:py + pad.shape[0], px:px + pad.shape[1]] = cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, f"ID {mid}", (px, py + pad.shape[0] + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, INK, 2, cv2.LINE_AA)
    title = f"{cfg.experiment_id}  {cfg.name}   |   Orbital Sentinel rack mat   |   print at 100% on A4 landscape"
    cv2.putText(img, title, (W // 2 - 1100, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "tools" / "rack_mat_A4.png"
    cv2.imwrite(str(out), build(str(root / "config" / "protocol_bas_exp07.json")), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print("wrote", out)
