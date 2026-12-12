import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SOURCE_IMAGE, SOURCE_WEBCAM, SOURCE_RTSP = "Image", "Webcam", "RTSP"
ALERT_CLASSES = ["Fire", "Smoke"]
CAMERA_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")


class EngineError(Exception):
    """An error whose message is safe to show to the user."""


def to_ui_detections(raw):
    """Convert detections from predict.detect() to the shape the UI uses."""
    return [{"class": d["label"].capitalize(), "confidence": d["confidence"], "bbox": d["box"]} for d in raw]


def best_per_class(detections):
    best = {}
    for d in detections:
        if d["class"] not in best or d["confidence"] > best[d["class"]]["confidence"]:
            best[d["class"]] = d
    return list(best.values())


def mask_url(url):
    """Hide user:password in a stream URL."""
    return re.sub(r"(://)[^/@\s]+@", r"\1***@", url)


def iso(moment: datetime | None):
    return moment.isoformat(timespec="seconds") if moment else None


def display_path(path: Path):
    """Path relative to the project when possible, so logs stay portable."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
