import json
import threading
from pathlib import Path

from detector.common import EngineError
from detector.predict import DEFAULT_CONFIDENCE, DEFAULT_IOU

DEFAULTS = {
    "confidence_threshold": DEFAULT_CONFIDENCE,
    "iou_threshold": DEFAULT_IOU,
    "max_inference_fps": 10.0,
    "alarm_enabled": True,
    "alarm_cooldown_seconds": 30.0,
    "incident_logging_enabled": True,
    "save_evidence_images": True,
    "incident_cooldown_seconds": 60.0,
    "rtsp_reconnect_delay_seconds": 5.0,
    "rtsp_max_reconnect_attempts": 10,
}


class SettingsStore:
    """Runtime settings, persisted as JSON."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._values = dict(DEFAULTS)
        try:
            self._apply(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass

    def _apply(self, changes):
        for key, value in changes.items():
            if key in DEFAULTS:
                self._values[key] = type(DEFAULTS[key])(value)

    def get(self):
        with self._lock:
            return dict(self._values)

    def update(self, changes):
        unknown = set(changes) - set(DEFAULTS)
        if unknown:
            raise EngineError(f"Unknown setting(s): {', '.join(sorted(unknown))}")
        with self._lock:
            self._apply(changes)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._values, indent=2))
            return dict(self._values)

    def reset(self):
        with self._lock:
            self._values = dict(DEFAULTS)
            self.path.unlink(missing_ok=True)
            return dict(self._values)
