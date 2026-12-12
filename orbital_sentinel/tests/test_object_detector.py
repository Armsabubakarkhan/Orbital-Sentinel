import numpy as np
import cv2
from pathlib import Path
import pytest
from src.object_detector import (COCO_CLASSES, Detection, check_containment, count_points_inside,
                                 decode_yolov8, letterbox, OnnxYoloDetector, resolve_tools)

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "models" / "yolov8n.onnx"


def fake_output(boxes):
    """boxes: list of (cx, cy, w, h, class_name, conf) in 640x640 letterbox space."""
    nc = len(COCO_CLASSES)
    out = np.zeros((1, 4 + nc, len(boxes)), dtype=np.float32)
    for i, (cx, cy, w, h, name, conf) in enumerate(boxes):
        out[0, 0:4, i] = [cx, cy, w, h]
        out[0, 4 + COCO_CLASSES.index(name), i] = conf
    return out


def test_letterbox_preserves_aspect_and_pads_to_square():
    img = np.zeros((480, 640, 3), np.uint8)
    out, scale, (left, top) = letterbox(img, 640)
    assert out.shape == (640, 640, 3) and scale == 1.0 and left == 0 and top == 80


def test_decode_maps_boxes_back_to_original_frame():
    # 640x480 frame -> scale 1, top pad 80: a box at letterbox (320, 400) is frame (320, 320)
    out = fake_output([(320, 400, 100, 60, "bottle", 0.9)])
    dets = decode_yolov8(out, 1.0, (0, 80), (480, 640), COCO_CLASSES, 0.25)
    assert len(dets) == 1 and dets[0].class_name == "bottle"
    x1, y1, x2, y2 = dets[0].bbox
    assert (x1, y1, x2, y2) == pytest.approx((270, 290, 370, 350))


def test_confidence_threshold_and_class_filter():
    out = fake_output([(100, 100, 50, 50, "bottle", 0.9), (300, 300, 50, 50, "cup", 0.9),
                       (500, 500, 50, 50, "scissors", 0.1)])
    all_ = decode_yolov8(out, 1.0, (0, 0), (640, 640), COCO_CLASSES, 0.25)
    assert {d.class_name for d in all_} == {"bottle", "cup"}
    only = decode_yolov8(out, 1.0, (0, 0), (640, 640), COCO_CLASSES, 0.25, allowed={"cup"})
    assert [d.class_name for d in only] == ["cup"]


def test_nms_removes_duplicate_but_keeps_different_classes():
    out = fake_output([(200, 200, 100, 100, "bottle", 0.9), (205, 202, 100, 100, "bottle", 0.7),
                       (200, 200, 100, 100, "cup", 0.8)])
    dets = decode_yolov8(out, 1.0, (0, 0), (640, 640), COCO_CLASSES, 0.25)
    assert sorted(d.class_name for d in dets) == ["bottle", "cup"]


def hand_at(cx, cy, spread=20):
    pts = np.zeros((21, 2))
    pts[:] = (cx, cy)
    for i, tip in enumerate([4, 8, 12, 16, 20]):
        pts[tip] = (cx + (i - 2) * spread, cy - 30)
    return pts


def test_containment_requires_hand_inside_tool_box():
    box = (100, 100, 200, 220)
    assert check_containment(box, hand_at(150, 160))            # gripping it
    assert not check_containment(box, hand_at(500, 400))        # nowhere near
    assert not check_containment(box, hand_at(390, 160), min_points=2)   # hand next to it, not on it


def test_wrist_only_standin_uses_single_point():
    assert check_containment((100, 100, 200, 220), np.array([[150.0, 160.0]]))
    assert not check_containment((100, 100, 200, 220), np.array([[450.0, 160.0]]))


def test_resolve_tools_drops_unmapped_classes():
    dets = [Detection("bottle", .9, (0, 0, 10, 10)), Detection("giraffe", .9, (0, 0, 10, 10))]
    out = resolve_tools(dets, lambda c: {"bottle": "vial"}.get(c))
    assert [d.tool for d in out] == ["vial"]


@pytest.mark.skipif(not MODEL.exists(), reason="bundled ONNX model not present")
def test_real_model_runs_and_reports_latency_on_a_blank_frame():
    det = OnnxYoloDetector(str(MODEL))
    assert det.detect(np.full((480, 640, 3), 127, np.uint8)) == []
    assert det.last_inference_ms > 0
