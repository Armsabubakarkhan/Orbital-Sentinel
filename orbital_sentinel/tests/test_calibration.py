import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from src.calibration import RackCalibrator, TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT


def draw_marker(frame, dictionary, marker_id, center, size=60):
    marker_img = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    marker_img = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
    x, y = int(center[0] - size / 2), int(center[1] - size / 2)
    frame[y:y + size, x:x + size] = marker_img
    return frame


def test_calibration_detects_four_markers_and_builds_homography():
    calibrator = RackCalibrator()
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    corners_px = {
        TOP_LEFT: (100, 100),
        TOP_RIGHT: (540, 100),
        BOTTOM_RIGHT: (540, 380),
        BOTTOM_LEFT: (100, 380),
    }
    for mid, center in corners_px.items():
        draw_marker(frame, calibrator.dictionary, mid, center)

    result = calibrator.detect(frame)
    assert result.calibrated is True
    assert result.homography is not None

    # A point near the top-left marker should map close to rack-space (0, 0)
    rack_pt = calibrator.to_rack_space(corners_px[TOP_LEFT], result.homography)
    assert abs(rack_pt[0]) < 0.15
    assert abs(rack_pt[1]) < 0.15

    # Round-trip: pixel -> rack -> pixel should approximately recover the point
    back = calibrator.to_pixel_space(rack_pt, result.inverse_homography)
    assert abs(back[0] - corners_px[TOP_LEFT][0]) < 5
    assert abs(back[1] - corners_px[TOP_LEFT][1]) < 5


def test_calibration_fails_gracefully_with_missing_markers():
    calibrator = RackCalibrator()
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    # Only draw 2 of the 4 required markers
    draw_marker(frame, calibrator.dictionary, TOP_LEFT, (100, 100))
    draw_marker(frame, calibrator.dictionary, TOP_RIGHT, (540, 100))

    result = calibrator.detect(frame)
    assert result.calibrated is False
    assert result.homography is None
