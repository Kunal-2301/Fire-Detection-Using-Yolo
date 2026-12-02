"""
Everything that touches the model lives in this file.

Images are handled in OpenCV's BGR order everywhere, because that is what
YOLO expects when you give it a numpy array.
"""
import os
import threading
from collections import deque

import cv2
import ultralytics

MODEL_PATH = os.path.join("model", "best.pt")

# Minimum confidence to accept a box.
# Lower  = catches more fires, but more false alarms.
# Higher = fewer false alarms, but may miss small fires.
CONFIDENCE = {"fire": 0.35, "smoke": 0.35}

# Box colours in BGR
COLORS = {"fire": (0, 0, 255), "smoke": (0, 165, 255)}

_model = None
_lock = threading.Lock()  # one prediction at a time


def get_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "model/best.pt not found. Train the model with research/trials.ipynb "
                "and copy best.pt into the model folder.")
        _model = ultralytics.YOLO(MODEL_PATH)
    return _model


def detect(frame):
    """Find fire and smoke in a BGR image. Returns a list of detections."""
    with _lock:
        model = get_model()
        result = model(frame, conf=min(CONFIDENCE.values()), verbose=False)[0]

    detections = []
    for box in result.boxes:
        label = result.names[int(box.cls)].lower()
        confidence = float(box.conf)
        if confidence < CONFIDENCE.get(label, 0.35):
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        detections.append({"label": label,
                           "confidence": round(confidence, 3),
                           "box": [x1, y1, x2, y2]})
    return detections


def get_status(labels):
    """Fire is more serious than smoke, so it is checked first."""
    if "fire" in labels:
        return "fire"
    if "smoke" in labels:
        return "smoke"
    return "clear"


def draw(frame, detections):
    """Return a copy of the image with boxes drawn on it."""
    image = frame.copy()
    thickness = max(2, image.shape[1] // 400)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = COLORS.get(d["label"], (255, 255, 255))
        text = f'{d["label"]} {d["confidence"]:.0%}'
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(image, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * thickness, color, thickness)
    return image


def to_jpeg(image):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


class AlarmFilter:
    """
    Reduces false alarms on video.

    A single frame can be wrong (a sunset, a red shirt, a lamp). So the alarm
    only turns on when fire/smoke is seen in at least `needed` of the last
    `window` frames.
    """

    def __init__(self, window=8, needed=5):
        self.needed = needed
        self.history = deque(maxlen=window)

    def update(self, detections):
        self.history.append({d["label"] for d in detections})
        confirmed = [label for label in ("fire", "smoke")
                     if sum(label in seen for seen in self.history) >= self.needed]
        return get_status(confirmed)


class PredictionPipeline:
    """Prediction for a single image file."""

    def __init__(self, filename):
        self.filename = filename

    def predict(self):
        image = cv2.imread(self.filename)  # already BGR
        if image is None:
            raise ValueError("Could not read the image. Use a JPG or PNG file.")
        detections = detect(image)
        status = get_status([d["label"] for d in detections])
        return status, detections, draw(image, detections)
