import logging
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2

from detector import predict
from detector.common import SOURCE_WEBCAM, EngineError, iso, mask_url, to_ui_detections

logger = logging.getLogger(__name__)

# OPENCV_FFMPEG_CAPTURE_OPTIONS is process-wide, so opening streams is serialised
_open_lock = threading.Lock()


class FpsMeter:
    def __init__(self):
        self._ticks = deque(maxlen=30)

    def tick(self):
        self._ticks.append(time.monotonic())

    def value(self):
        ticks = list(self._ticks)
        if len(ticks) < 2 or time.monotonic() - ticks[-1] > 2:
            return 0.0
        return (len(ticks) - 1) / max(ticks[-1] - ticks[0], 1e-6)


class CameraWorker:
    """Reads a webcam or stream and runs detection on it.

    One thread reads frames (and reconnects); another runs YOLO on the newest
    frame only, so a slow model never delays the video.
    """

    def __init__(self, engine, camera_id, source_type, source, transport_mode=None):
        self.engine = engine
        self.camera_id = camera_id
        self.source_type = source_type
        self.source = source
        self.transport_mode = transport_mode  # auto | udp | tcp (RTSP only)
        self.transport = None  # transport actually in use
        self._first_transport = "udp"

        self.state = "starting"
        self.running = True
        self.last_error = None
        self.reconnect_attempts = 0
        self.frames_processed = 0
        self.started_at = datetime.now()
        self.last_frame_at = None
        self.inference_ms = None
        self.analysed_at = None

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._raw = []
        self._detections = []
        self._alarm_filter = predict.AlarmFilter()
        self._capture_fps, self._processing_fps = FpsMeter(), FpsMeter()

        self._is_file = isinstance(source, str) and os.path.isfile(source)
        self._frame_delay = 0.0
        self._read_thread = threading.Thread(target=self._read, daemon=True, name=f"read-{camera_id}")
        self._detect_thread = threading.Thread(target=self._detect, daemon=True, name=f"detect-{camera_id}")
        self._read_thread.start()
        self._detect_thread.start()

    def stop(self):
        self._stop.set()
        self._read_thread.join(timeout=6)  # release the camera before it can be opened again
        self.running = False

    def _fail(self, message):
        self.state, self.last_error, self.running = "error", message, False
        self._stop.set()

    def _open(self):
        """Returns (capture, error message)."""
        if self.source_type == SOURCE_WEBCAM:
            cap = cv2.VideoCapture(int(self.source))
            if cap.isOpened():
                return cap, None
            cap.release()
            return None, (f"Cannot open camera {self.source}. Close other apps using it and check the "
                          "camera permission of the app that started Streamlit.")

        if isinstance(self.source, str) and self.source.lower().startswith("rtsp"):
            if self.transport_mode in ("udp", "tcp"):
                modes = [self.transport_mode]
            else:
                modes = [self._first_transport, "tcp" if self._first_transport == "udp" else "udp"]
            for mode in modes:
                with _open_lock:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{mode}"
                    cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                if cap.isOpened():
                    self.transport = mode
                    return cap, None
                cap.release()
            return None, "Could not open the stream. Check the IP address, port, path, username and password."

        cap = cv2.VideoCapture(self.source)  # http(s) stream or a local video file
        if cap.isOpened():
            return cap, None
        cap.release()
        return None, "Could not open the video source."

    def _retry_or_fail(self, message, got_frames):
        """Wait before reconnecting. Returns False when the camera gives up."""
        config = self.engine.settings.get()
        self.reconnect_attempts += 1
        limit = config["rtsp_max_reconnect_attempts"]
        if self.source_type == SOURCE_WEBCAM:
            self._fail(message)
            return False
        if limit > 0 and self.reconnect_attempts > limit:
            self._fail(f"{message} Gave up after {limit} attempts.")
            return False
        if self.transport_mode == "auto" and not got_frames:
            # the stream opened but sent nothing: try the other transport next time
            self._first_transport = "tcp" if self._first_transport == "udp" else "udp"
        self.state, self.last_error = "reconnecting", message
        return not self._stop.wait(config["rtsp_reconnect_delay_seconds"])

    def _read(self):
        cap = None
        got_frames = False
        try:
            while not self._stop.is_set():
                if cap is None:
                    cap, error = self._open()
                    got_frames = False
                    if cap is None:
                        if not self._retry_or_fail(error, got_frames):
                            break
                        continue
                    if self._is_file:
                        self._frame_delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or 25)

                ok, frame = cap.read()
                if ok and frame is not None:
                    got_frames = True
                    with self._lock:
                        self._frame, self._frame_id = frame, self._frame_id + 1
                    self.state, self.last_error, self.reconnect_attempts = "connected", None, 0
                    self.last_frame_at = datetime.now()
                    self._capture_fps.tick()
                    if self._frame_delay:
                        self._stop.wait(self._frame_delay)  # play files at their real speed
                    continue

                cap.release()
                cap = None
                if self._is_file:
                    self.state, self.last_error = "stopped", "Video file finished."
                    break
                if not self._retry_or_fail("Connection to the camera lost.", got_frames):
                    break
        finally:
            if cap is not None:
                cap.release()
            self.running = False
            self._stop.set()
            if self.state not in ("error", "stopped"):
                self.state = "stopped"

    def _detect(self):
        last_id = 0
        while not self._stop.is_set():
            with self._lock:
                frame, frame_id = self._frame, self._frame_id
            if frame is None or frame_id == last_id:
                self._stop.wait(0.01)
                continue
            last_id = frame_id

            started = time.perf_counter()
            try:
                raw, milliseconds = self.engine.infer(frame)
            except EngineError as error:
                self._fail(str(error))
                break
            except Exception as error:
                logger.exception("Detection failed on %s", self.camera_id)
                self._fail(f"Detection failed: {error}")
                break

            confirmed = self._alarm_filter.update(raw)
            detections = to_ui_detections(raw)
            with self._lock:
                self._raw, self._detections = raw, detections
            self.inference_ms, self.analysed_at = milliseconds, datetime.now()
            self.frames_processed += 1
            self._processing_fps.tick()

            confirmed_detections = [d for d in detections if d["class"].lower() in confirmed]
            if confirmed_detections:
                self.engine.register(self.source_type, self.camera_id, confirmed_detections,
                                     lambda frame=frame, raw=raw: predict.draw(frame, raw))

            interval = 1 / max(self.engine.settings.get()["max_inference_fps"], 0.5)
            self._stop.wait(max(0.0, interval - (time.perf_counter() - started)))

    def jpeg(self, max_width=960):
        """Latest frame with the latest boxes drawn on it."""
        with self._lock:
            frame, raw = self._frame, self._raw
        if frame is None:
            return None
        image = predict.draw(frame, raw)
        height, width = image.shape[:2]
        if max_width and width > max_width:
            image = cv2.resize(image, (max_width, int(height * max_width / width)), interpolation=cv2.INTER_AREA)
        return predict.to_jpeg(image)

    def status(self):
        return {
            "camera_id": self.camera_id,
            "source_type": self.source_type,
            "source": f"Camera {self.source}" if self.source_type == SOURCE_WEBCAM else mask_url(str(self.source)),
            "state": self.state,
            "running": self.running,
            "processing_fps": round(self._processing_fps.value(), 1),
            "capture_fps": round(self._capture_fps.value(), 1),
            "frames_processed": self.frames_processed,
            "reconnect_attempts": self.reconnect_attempts,
            "last_error": self.last_error,
            "started_at": iso(self.started_at),
            "last_frame_at": iso(self.last_frame_at),
            "transport_mode": self.transport_mode,
            "transport": self.transport,
        }

    def result(self):
        with self._lock:
            detections = list(self._detections)
        return {
            "camera_id": self.camera_id,
            "status": self.status(),
            "detected": bool(detections),
            "detections": detections,
            "inference_ms": self.inference_ms,
            "analysed_at": iso(self.analysed_at),
            "last_alarm": self.engine.alarms.latest_for_camera(self.camera_id),
        }
