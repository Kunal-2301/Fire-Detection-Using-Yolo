import base64
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from detector import predict
from detector.alarms import SUPPRESSED, AlarmCenter
from detector.camera import CameraWorker
from detector.common import (
    ALERT_CLASSES,
    CAMERA_ID_PATTERN,
    ROOT,
    SOURCE_IMAGE,
    SOURCE_RTSP,
    SOURCE_WEBCAM,
    EngineError,
    best_per_class,
    display_path,
    iso,
    to_ui_detections,
)
from detector.incidents import IncidentLog, IncidentTracker
from detector.settings import SettingsStore


class Engine:
    """Everything the dashboard needs: model, cameras, incidents, alarms and settings."""

    def __init__(self, root=ROOT):
        self.settings = SettingsStore(root / "config" / "runtime_settings.json")
        self.incidents = IncidentLog(root / "logs" / "fire_incidents.xlsx", root / "evidence")
        self.alarms = AlarmCenter(self.settings)
        self.tracker = IncidentTracker()
        self.cameras = {}
        self._cameras_lock = threading.Lock()
        self._loaded_at = None

    # model

    def model_status(self):
        shown = display_path(ROOT / "model" / "best.pt")
        try:
            predict.get_model()
        except FileNotFoundError as error:
            return {"loaded": False, "weights_path": shown, "message": str(error)}
        except Exception as error:
            return {"loaded": False, "weights_path": shown, "message": f"Could not load {shown}: {error}"}
        self._loaded_at = self._loaded_at or datetime.now()
        return {"loaded": True, "weights_path": shown, "message": f"Model loaded from {shown}"}

    def model_info(self):
        info = self.model_status()
        info.update(device=None, class_names=[], alert_classes=ALERT_CLASSES, weights_size_mb=None,
                    loaded_at=iso(self._loaded_at))
        if os.path.exists(predict.MODEL_PATH):
            info["weights_size_mb"] = round(os.path.getsize(predict.MODEL_PATH) / 1_048_576, 1)
        if info["loaded"]:
            model = predict.get_model()
            info["class_names"] = [str(name) for name in model.names.values()]
            info["device"] = str(getattr(model, "device", "cpu"))
        return info

    def reload_model(self):
        self._loaded_at = None
        try:
            predict.reload_model()
        except FileNotFoundError:
            pass  # model_status() reports it
        return self.model_status()

    def infer(self, frame):
        """Run YOLO with the current settings. Returns (detections, milliseconds)."""
        config = self.settings.get()
        started = time.perf_counter()
        try:
            raw = predict.detect(frame, conf=config["confidence_threshold"], iou=config["iou_threshold"])
        except FileNotFoundError as error:
            raise EngineError(str(error)) from error
        return raw, (time.perf_counter() - started) * 1000

    # images

    def detect_image(self, data):
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise EngineError("Could not read the image. Use a JPG or PNG file.")
        raw, milliseconds = self.infer(frame)
        detections = to_ui_detections(raw)
        annotated = predict.draw(frame, raw)
        alarm, incident_ids = self.register(SOURCE_IMAGE, None, detections, lambda: annotated, one_shot=True)
        height, width = frame.shape[:2]
        return {
            "detected": bool(detections),
            "detections": detections,
            "inference_ms": milliseconds,
            "image_width": width,
            "image_height": height,
            "processed_image_base64": base64.b64encode(predict.to_jpeg(annotated)).decode(),
            "alarm": alarm,
            "incident_ids": incident_ids,
        }

    # incidents and alarms

    def register(self, source, camera_id, detections, annotated, one_shot=False):
        """Turn detections into an alarm and logged incidents.

        `annotated` is a callable that returns the image to save as evidence.
        An uploaded image always counts as a new incident; for video, the
        tracker only reports classes that were not already burning.
        """
        if not detections:
            return None, []
        config = self.settings.get()
        if one_shot:
            new = best_per_class(detections)
        else:
            key = f"{source}:{camera_id or '-'}"
            new = self.tracker.new_incidents(key, detections, config["incident_cooldown_seconds"])
        if not new:
            return None, []

        alarm = self.alarms.raise_alarm(source, camera_id, new, use_cooldown=not one_shot)
        incident_ids = []
        if config["incident_logging_enabled"]:
            image_path = None
            if config["save_evidence_images"]:
                image_path = self.incidents.save_evidence(annotated(), source, camera_id, [d["class"] for d in new])
            status = alarm["status"] if alarm else SUPPRESSED
            incident_ids = self.incidents.log(source, camera_id, new, status, image_path)
        return alarm, incident_ids

    # cameras

    def _start(self, camera_id, source_type, source, transport_mode=None):
        if not CAMERA_ID_PATTERN.match(camera_id):
            raise EngineError("Camera ID may only contain letters, digits, '-' and '_' (max 40 characters).")
        model = self.model_status()
        if not model["loaded"]:
            raise EngineError(model["message"])
        with self._cameras_lock:
            existing = self.cameras.get(camera_id)
            if existing and existing.running:
                raise EngineError(f"Camera '{camera_id}' is already running.")
            if existing:
                existing.stop()
            self.cameras[camera_id] = CameraWorker(self, camera_id, source_type, source, transport_mode)

    def start_webcam(self, camera_index, camera_id="webcam"):
        self._start(camera_id, SOURCE_WEBCAM, int(camera_index))

    def start_rtsp(self, url, camera_id, transport=None):
        url = (url or os.getenv("RTSP_URL") or "").strip()
        if not url:
            raise EngineError("No stream URL given and RTSP_URL is not set in .env.")
        is_rtsp = url.lower().startswith("rtsp")  # transport only applies to RTSP URLs
        mode = (transport or os.getenv("RTSP_TRANSPORT", "auto")) if is_rtsp else None
        self._start(camera_id, SOURCE_RTSP, url, mode)

    def stop(self, camera_id=None, source_type=None):
        """Stop one camera, or all cameras (optionally only of one source type)."""
        with self._cameras_lock:
            stopped = [w for w in self.cameras.values()
                       if camera_id in (None, w.camera_id) and source_type in (None, w.source_type)]
            for worker in stopped:
                del self.cameras[worker.camera_id]
        for worker in stopped:
            worker.stop()

    def camera(self, camera_id):
        worker = self.cameras.get(camera_id)
        if worker is None:
            raise EngineError(f"Camera '{camera_id}' is not running.")
        return worker

    def camera_statuses(self):
        return [worker.status() for worker in list(self.cameras.values())]

    def active_camera_count(self):
        return sum(1 for status in self.camera_statuses() if status["running"])

    def static_config(self):
        return {
            "camera_index": int(os.getenv("CAMERA_INDEX", "0")),
            "rtsp_url_configured": bool(os.getenv("RTSP_URL")),
            "rtsp_transport": os.getenv("RTSP_TRANSPORT", "auto"),
            "model_weights": display_path(ROOT / "model" / "best.pt"),
            "alert_classes": ", ".join(ALERT_CLASSES),
            "incidents_file": display_path(self.incidents.excel_path),
            "evidence_dir": display_path(self.incidents.evidence_dir),
        }
