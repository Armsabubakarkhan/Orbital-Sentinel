"""
Hand and body tracking backends.

MediaPipeBackend runs MediaPipe Hands (21 landmarks per hand) and
MediaPipe Pose. When a hand is occluded by the object it is gripping
(common), the body-pose wrist is used as a lower-confidence stand-in so
tracking does not flicker.

The interface is small on purpose so a different tracker (for example a
fine-tuned YOLOv8-Pose or a future 3D model) can replace it without
touching the protocol or GUI code.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Landmark:
    x: float
    y: float
    score: float = 1.0


@dataclass
class Hand:
    points: np.ndarray               # (21, 2) pixels, or (1, 2) for a wrist-only stand-in
    score: float = 1.0
    source: str = "hand"             # "hand" | "wrist"
    label: str = ""                  # "Left" / "Right" when known

    @property
    def palm(self) -> Tuple[float, float]:
        pts = np.asarray(self.points, dtype=float)
        if pts.shape[0] >= 21:
            p = pts[[0, 5, 9, 13, 17]].mean(axis=0)
        else:
            p = pts.mean(axis=0)
        return (float(p[0]), float(p[1]))


@dataclass
class DetectionResult:
    hands: List[Hand] = field(default_factory=list)
    pose: Dict[str, Landmark] = field(default_factory=dict)


HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class PoseBackend(ABC):
    name = "backend"

    @abstractmethod
    def process(self, frame_bgr: np.ndarray) -> DetectionResult:
        ...

    def draw(self, frame_bgr: np.ndarray, result: DetectionResult) -> np.ndarray:
        import cv2
        for hand in result.hands:
            pts = np.asarray(hand.points, dtype=int)
            color = (200, 160, 60) if hand.source == "hand" else (120, 120, 120)
            if pts.shape[0] >= 21:
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame_bgr, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame_bgr, tuple(p), 3, color, -1, cv2.LINE_AA)
        for name, lm in result.pose.items():
            if lm.score >= 0.4:
                cv2.circle(frame_bgr, (int(lm.x), int(lm.y)), 5, (160, 160, 160), 1, cv2.LINE_AA)
        return frame_bgr

    def close(self):
        pass


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"

    def __init__(self, min_detection_confidence: float = 0.5, hand_complexity: int = 0,
                 pose_complexity: int = 1):
        # Pose complexity 1 is used because its model file ships inside the mediapipe wheel.
        # Complexity 0 (lite) is downloaded from the internet on first use, which would break
        # an offline demo.
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "This mediapipe version has no 'solutions' API. Install the pinned version: "
                "pip install \"mediapipe>=0.10.14,<0.10.30\" (Python 3.9 to 3.12).")
        self._mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=2, model_complexity=hand_complexity,
            min_detection_confidence=min_detection_confidence, min_tracking_confidence=0.5)
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=pose_complexity,
            min_detection_confidence=min_detection_confidence, min_tracking_confidence=0.5)

    def process(self, frame_bgr: np.ndarray) -> DetectionResult:
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = DetectionResult()

        hr = self.hands.process(rgb)
        if hr.multi_hand_landmarks:
            handed = hr.multi_handedness or []
            for i, hl in enumerate(hr.multi_hand_landmarks):
                pts = np.array([[lm.x * w, lm.y * h] for lm in hl.landmark], dtype=float)
                label = handed[i].classification[0].label if i < len(handed) else ""
                score = handed[i].classification[0].score if i < len(handed) else 1.0
                result.hands.append(Hand(pts, float(score), "hand", label))

        pr = self.pose.process(rgb)
        if pr.pose_landmarks:
            P = self._mp.solutions.pose.PoseLandmark
            lms = pr.pose_landmarks.landmark
            for name, idx in (("left_wrist", P.LEFT_WRIST), ("right_wrist", P.RIGHT_WRIST),
                              ("left_shoulder", P.LEFT_SHOULDER), ("right_shoulder", P.RIGHT_SHOULDER)):
                lm = lms[idx]
                result.pose[name] = Landmark(lm.x * w, lm.y * h, lm.visibility)
            # wrist stand-in when the hand model lost the hand (occlusion by a gripped tool)
            for name in ("left_wrist", "right_wrist"):
                lm = result.pose.get(name)
                if lm is None or lm.score < 0.6 or not (0 <= lm.x < w and 0 <= lm.y < h):
                    continue
                near = any(np.hypot(*(np.asarray(hd.palm) - (lm.x, lm.y))) < 0.12 * max(h, w)
                           for hd in result.hands)
                if not near:
                    result.hands.append(Hand(np.array([[lm.x, lm.y]]), lm.score, "wrist", name))
        return result

    def close(self):
        self.hands.close()
        self.pose.close()


class ScriptedBackend(PoseBackend):
    """Deterministic backend for automated tests: one DetectionResult
    per call (the last one repeats)."""
    name = "scripted"

    def __init__(self, per_call: List[DetectionResult]):
        self.per_call = per_call
        self.i = 0

    def process(self, frame_bgr):
        r = self.per_call[min(self.i, len(self.per_call) - 1)]
        self.i += 1
        return r
