"""
Object / tool detection and hand-object containment.

Detector: a YOLOv8 network exported to ONNX and executed with OpenCV's
DNN module. That keeps the install small (no PyTorch needed at demo
time), starts fast and runs fully offline: the weights ship inside the
project folder.

The bundled model is the pretrained COCO YOLOv8n. COCO has no pipette or
sample vial, so the protocol file maps everyday props onto the protocol's
tool names (for example bottle -> vial). That mapping is a stand-in. When
a BAS-specific model has been fine-tuned, export it to ONNX and pass
--model / --classes; nothing else in the pipeline changes.

Containment: a tool counts as "in the hand" only when enough hand key
points (palm centre and fingertips) lie inside the tool's bounding box,
which is stricter than the hand merely being near the tool.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

BBox = Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: BBox
    tool: Optional[str] = None   # protocol tool name this detection stands in for

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class ObjectDetector:
    name = "none"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        return []

    def close(self):
        pass


class NullDetector(ObjectDetector):
    """Used when no model is available or --detector none is passed.
    The protocol then falls back to zone-only matching (tools are not
    verified) and the GUI says so."""
    name = "none"


class ScriptedDetector(ObjectDetector):
    """Deterministic detector for automated tests."""
    name = "scripted"

    def __init__(self, per_call: Sequence[List[Detection]]):
        self.per_call = list(per_call)
        self.i = 0

    def detect(self, frame_bgr):
        out = self.per_call[min(self.i, len(self.per_call) - 1)] if self.per_call else []
        self.i += 1
        return list(out)


def letterbox(img: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = size - nw, size - nh
    left, top = pad_w // 2, pad_h // 2
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, scale, (left, top)


def decode_yolov8(output: np.ndarray, scale: float, pad: Tuple[int, int],
                  frame_shape: Tuple[int, int], class_names: Sequence[str],
                  conf_threshold: float, allowed: Optional[set] = None,
                  nms_iou: float = 0.45) -> List[Detection]:
    """Turn a raw YOLOv8 ONNX output (1, 4+nc, N) into Detections."""
    pred = np.squeeze(output, axis=0)
    channels = 4 + len(class_names)
    if pred.shape[0] == channels and pred.shape[1] != channels:
        pred = pred.T                           # (N, 4+nc)
    elif pred.shape[1] != channels and pred.shape[0] < pred.shape[1]:
        pred = pred.T
    boxes_cxcywh = pred[:, :4]
    scores = pred[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confs = scores[np.arange(scores.shape[0]), class_ids]

    keep = confs >= conf_threshold
    if allowed is not None:
        names_ok = np.array([class_names[c] in allowed if c < len(class_names) else False
                             for c in class_ids])
        keep &= names_ok
    if not np.any(keep):
        return []
    boxes_cxcywh, class_ids, confs = boxes_cxcywh[keep], class_ids[keep], confs[keep]

    left, top = pad
    h, w = frame_shape
    x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2 - left) / scale
    y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2 - top) / scale
    x2 = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2 - left) / scale
    y2 = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2 - top) / scale
    x1, x2 = np.clip(x1, 0, w - 1), np.clip(x2, 0, w - 1)
    y1, y2 = np.clip(y1, 0, h - 1), np.clip(y2, 0, h - 1)

    dets: List[Detection] = []
    # class-aware NMS: offset boxes by class id so different classes never suppress each other
    offsets = class_ids.astype(np.float32) * 10000.0
    nms_boxes = [[float(a + o), float(b), float(c - a), float(d - b)]
                 for a, b, c, d, o in zip(x1, y1, x2, y2, offsets)]
    idxs = cv2.dnn.NMSBoxes(nms_boxes, [float(c) for c in confs], conf_threshold, nms_iou)
    for i in np.array(idxs).flatten():
        cid = int(class_ids[i])
        name = class_names[cid] if cid < len(class_names) else str(cid)
        dets.append(Detection(name, float(confs[i]),
                              (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]))))
    dets.sort(key=lambda d: -d.confidence)
    return dets


class OnnxYoloDetector(ObjectDetector):
    name = "yolov8-onnx"

    def __init__(self, model_path: str, class_names: Optional[Sequence[str]] = None,
                 conf_threshold: float = 0.25, input_size: Optional[int] = None,
                 allowed_classes: Optional[Sequence[str]] = None):
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"detector model not found: {p}")
        self.net = cv2.dnn.readNetFromONNX(str(p))
        self.class_names = list(class_names) if class_names else list(COCO_CLASSES)
        self.conf_threshold = conf_threshold
        if input_size is None:
            m = re.search(r"_(\d{3})(?:\D|$)", p.stem)
            input_size = int(m.group(1)) if m else 640
        self.input_size = input_size
        self.allowed = set(allowed_classes) if allowed_classes else None
        self.last_inference_ms = 0.0
        self.model_path = str(p)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        import time
        t0 = time.perf_counter()
        img, scale, pad = letterbox(frame_bgr, self.input_size)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (self.input_size, self.input_size),
                                      swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()
        dets = decode_yolov8(out, scale, pad, frame_bgr.shape[:2], self.class_names,
                             self.conf_threshold, self.allowed)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return dets


def load_class_names(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------- containment
def _expand(b: BBox, margin: float) -> BBox:
    x1, y1, x2, y2 = b
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return (x1 - mx, y1 - my, x2 + mx, y2 + my)


def containment_points(hand_points_px: np.ndarray) -> List[Tuple[float, float]]:
    """Palm centre + five fingertips from a 21-point MediaPipe hand,
    or the single wrist point when only the body pose is available."""
    pts = np.asarray(hand_points_px, dtype=float)
    if pts.shape[0] >= 21:
        palm = pts[[0, 5, 9, 13, 17]].mean(axis=0)
        tips = pts[[4, 8, 12, 16, 20]]
        return [tuple(palm)] + [tuple(t) for t in tips]
    return [tuple(p) for p in pts]


def count_points_inside(bbox: BBox, points: Sequence[Tuple[float, float]],
                        margin: float = 0.12) -> int:
    x1, y1, x2, y2 = _expand(bbox, margin)
    return sum(1 for (x, y) in points if x1 <= x <= x2 and y1 <= y <= y2)


def check_containment(bbox: BBox, hand_points_px: np.ndarray,
                      min_points: int = 2, margin: float = 0.12) -> bool:
    pts = containment_points(hand_points_px)
    need = min(min_points, len(pts))
    return count_points_inside(bbox, pts, margin) >= need


def resolve_tools(detections: List[Detection], class_to_tool) -> List[Detection]:
    """Attach the protocol tool name to each detection; drop unmapped ones."""
    out = []
    for d in detections:
        tool = class_to_tool(d.class_name)
        if tool is not None:
            d.tool = tool
            out.append(d)
    return out
