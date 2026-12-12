"""Shared helpers: a scripted hand that visits each step zone, and a moving-object test video."""
import numpy as np
import cv2
from src.pose_backend import PoseBackend, DetectionResult, Hand

W, H, FPS = 640, 360, 15
CENTERS = [(0.17, 0.74), (0.5, 0.5), (0.5, 0.5), (0.83, 0.5), (0.765, 0.15)]
SEG = 1.8          # seconds per step


def pos_at(i):
    seg = int((i / FPS) // SEG)
    return CENTERS[min(seg, 4)]


class ScriptedHand(PoseBackend):
    name = "scripted"

    def __init__(self):
        self.i = 0

    def process(self, frame):
        px, py = pos_at(self.i); self.i += 1
        cx, cy = px * W, py * H
        pts = np.array([[cx + (k % 5 - 2) * 4, cy + (k // 5 - 2) * 4] for k in range(21)], float)
        return DetectionResult(hands=[Hand(pts)], pose={})


def write_video(path, seconds=11):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(FPS * seconds)):
        f = np.full((H, W, 3), (70, 62, 55), np.uint8)
        px, py = pos_at(i)
        cx, cy = int(px * W), int(py * H)
        cv2.circle(f, (cx, cy), 34, (190, 170, 150), -1)
        cv2.rectangle(f, (cx - 20, cy + 10), (cx + 60, cy + 60), (150, 130, 200), -1)
        w.write(f)
    w.release()
    return str(path)
