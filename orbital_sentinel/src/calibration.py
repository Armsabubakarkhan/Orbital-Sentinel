"""
Rack calibration — the project's answer to the PS's optional
"orientation-agnostic" challenge, implemented in a way that is honest
about what it does and does not solve.

Full 3D Human Mesh Recovery (HMR) relative to the payload rack (as
described in the Astronaut Pose Net literature) needs training data
this project does not have. What IS buildable and genuinely useful
right now is a 2D rack-relative reference frame: four fiducial
(ArUco) markers are placed at the corners of the experiment rack.
Wherever the camera or the astronaut is rotated, as long as the four
markers are visible, we can compute a homography that maps pixel
coordinates into a canonical "rack space" (a unit square). Every
step's target zone is then defined in rack space, not in raw pixel
space — so the system does not silently assume a fixed "floor" or
"up". This is Phase 1's real, working implementation of "relative to
the rack, not the floor". Phase 2 (full 3D HMR) is future work and is
documented as such in the project handbook.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np
import cv2

# The four marker IDs expected at the rack corners, in this fixed order.
TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT = 0, 1, 2, 3
CORNER_ORDER = [TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT]


@dataclass
class CalibrationResult:
    calibrated: bool
    homography: Optional[np.ndarray]  # pixel -> rack-space (0..1, 0..1)
    inverse_homography: Optional[np.ndarray]  # rack-space -> pixel
    marker_pixel_centers: Dict[int, Tuple[float, float]]


class RackCalibrator:
    """Detects ArUco markers at the rack's four corners and computes the
    pixel <-> rack-space homography. Falls back cleanly (calibrated=False)
    if fewer than four markers are visible, so the rest of the pipeline
    can still run in a degraded (pixel-space) mode rather than crashing.
    """

    def __init__(self, dictionary=cv2.aruco.DICT_4X4_50):
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary)
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)
        self._last_result = CalibrationResult(False, None, None, {})

    def detect(self, frame_bgr: np.ndarray) -> CalibrationResult:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        centers: Dict[int, Tuple[float, float]] = {}
        if ids is not None:
            for corner_set, marker_id in zip(corners, ids.flatten()):
                pts = corner_set.reshape(4, 2)
                cx, cy = pts.mean(axis=0)
                centers[int(marker_id)] = (float(cx), float(cy))

        if all(mid in centers for mid in CORNER_ORDER):
            src = np.array([centers[m] for m in CORNER_ORDER], dtype=np.float32)
            dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
            H, _ = cv2.findHomography(src, dst)
            H_inv, _ = cv2.findHomography(dst, src)
            self._last_result = CalibrationResult(True, H, H_inv, centers)
        else:
            self._last_result = CalibrationResult(False, None, None, centers)
        return self._last_result

    @property
    def last_result(self) -> CalibrationResult:
        return self._last_result

    @staticmethod
    def to_rack_space(point_px: Tuple[float, float], homography: np.ndarray) -> Tuple[float, float]:
        pt = np.array([[point_px]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, homography)
        x, y = out[0][0]
        return float(x), float(y)

    @staticmethod
    def to_pixel_space(point_rack: Tuple[float, float], inverse_homography: np.ndarray) -> Tuple[float, float]:
        pt = np.array([[point_rack]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, inverse_homography)
        x, y = out[0][0]
        return float(x), float(y)
