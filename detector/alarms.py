import logging
import threading
import time
import uuid
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

TRIGGERED, MUTED, SUPPRESSED = "Alarm Triggered", "Muted", "Suppressed (cooldown)"


class AlarmCenter:
    """Keeps recent alarm events. The browser plays the sound (see frontend/components/alerts.py)."""

    def __init__(self, settings):
        self._settings = settings
        self._last_alarm = {}  # "source:camera" -> time.monotonic()
        self._history = deque(maxlen=50)
        self._lock = threading.Lock()

    def raise_alarm(self, source, camera_id, detections, use_cooldown=True):
        """Record an alarm. Returns None while the camera is still in its cooldown."""
        config = self._settings.get()
        key = f"{source}:{camera_id or '-'}"
        now = time.monotonic()
        with self._lock:
            last = self._last_alarm.get(key)
            if use_cooldown and last is not None and now - last < config["alarm_cooldown_seconds"]:
                return None
            self._last_alarm[key] = now
            event = {
                "alarm_id": uuid.uuid4().hex[:12],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": source,
                "camera_id": camera_id,
                "classes": sorted({d["class"] for d in detections}),
                "max_confidence": max(d["confidence"] for d in detections),
                "status": TRIGGERED if config["alarm_enabled"] else MUTED,
            }
            self._history.append(event)
        logger.warning("%s: %s %s %s", event["status"], source, camera_id or "-", event["classes"])
        return event

    def latest(self):
        with self._lock:
            return self._history[-1] if self._history else None

    def latest_for_camera(self, camera_id):
        with self._lock:
            return next((e for e in reversed(self._history) if e["camera_id"] == camera_id), None)
