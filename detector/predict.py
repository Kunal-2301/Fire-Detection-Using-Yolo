import os
import threading
from collections import deque

import cv2
import ultralytics

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "best.pt")

DEFAULT_CONFIDENCE = 0.35
DEFAULT_IOU = 0.7

BOX_COLORS = {"fire": (0, 0, 255), "smoke": (0, 165, 255)}  # BGR

_model = None
_lock = threading.Lock()  # YOLO inference is not thread-safe


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "model/best.pt not found. Train a model with research/trials.ipynb "
                "and copy best.pt into the model folder."
            )
        _model = ultralytics.YOLO(MODEL_PATH)
    return _model


def reload_model():
    global _model
    with _lock:
        _model = None
    return get_model()


def detect(frame, conf=DEFAULT_CONFIDENCE, iou=DEFAULT_IOU):
    """Run YOLO on a BGR image and return [{"label", "confidence", "box": [x1, y1, x2, y2]}]."""
    with _lock:
        result = get_model()(frame, conf=conf, iou=iou, verbose=False)[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        detections.append({
            "label": result.names[int(box.cls)].lower(),
            "confidence": round(float(box.conf), 3),
            "box": [x1, y1, x2, y2],
        })
    return detections


def draw(frame, detections):
    image = frame.copy()
    thickness = max(2, image.shape[1] // 400)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = BOX_COLORS.get(d["label"], (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(image, f'{d["label"]} {d["confidence"]:.0%}', (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thickness, color, thickness)
    return image


def to_jpeg(image):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


class AlarmFilter:
    """Suppress one-frame false positives on video.

    A label counts as confirmed once it appears in at least `needed` of the last `window` frames.
    """

    def __init__(self, window=8, needed=5):
        self.needed = needed
        self.history = deque(maxlen=window)

    def update(self, detections):
        self.history.append({d["label"] for d in detections})
        return {
            label for label in BOX_COLORS
            if sum(label in seen for seen in self.history) >= self.needed
        }
