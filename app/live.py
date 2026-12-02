"""
Live detection: webcam frames sent by the browser, and RTSP streams read by
the server (browsers cannot open RTSP directly).
"""
import os
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

from app.predict import AlarmFilter, detect, draw, get_model, to_jpeg
from app.utils import encodeImage

live = Blueprint("live", __name__)


# --------------------------------------------------------------------------
# Webcam
# --------------------------------------------------------------------------
webcam_alarm = AlarmFilter()


@live.route("/api/webcam", methods=["POST"])
def api_webcam():
    global webcam_alarm
    if request.form.get("reset") == "1":  # camera was just started
        webcam_alarm = AlarmFilter()

    file = request.files.get("image")
    data = file.read() if file else b""
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        return jsonify({"error": "No valid image provided"}), 400

    try:
        detections = detect(frame)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    return jsonify({"status": webcam_alarm.update(detections),
                    "detections": detections,
                    "annotated": encodeImage(to_jpeg(draw(frame, detections)))})


# --------------------------------------------------------------------------
# RTSP / network stream
# --------------------------------------------------------------------------
class StreamWorker:
    """
    Two threads:
      _read   grabs frames as fast as the camera sends them
      _detect runs the model on the newest frame only
    This way a slow model never makes the video fall behind.
    """

    MAX_FAILURES = 5  # reconnect attempts before giving up

    def __init__(self, source):
        # "0" means the first camera plugged into this computer
        self.source = int(source) if source.isdigit() else source
        self.frame = None
        self.frame_id = 0
        self.detections = []
        self.status = "clear"
        self.error = None
        self.running = True
        self.alarm = AlarmFilter()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._detect, daemon=True).start()

    def stop(self):
        self.running = False

    def _open(self):
        if isinstance(self.source, str) and self.source.lower().startswith("rtsp"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        return cv2.VideoCapture(self.source)

    def _read(self):
        cap = self._open()
        # A video file would be read instantly, so play it at its real speed
        is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or 25) if is_file else 0
        failures = 0

        while self.running:
            ok, frame = cap.read()
            if ok:
                failures = 0
                self.frame = frame
                self.frame_id += 1
                time.sleep(delay)
                continue

            if is_file:
                self.error = "Video file finished."
                break
            failures += 1
            if failures > self.MAX_FAILURES:
                self.error = ("Could not read the stream. Check the IP address, port, path, "
                              "username and password.")
                break
            cap.release()
            time.sleep(1)
            cap = self._open()  # try to reconnect

        cap.release()
        self.running = False

    def _detect(self):
        last_id = 0
        while self.running:
            if self.frame_id == last_id:
                time.sleep(0.01)
                continue
            last_id = self.frame_id
            try:
                self.detections = detect(self.frame)
                self.status = self.alarm.update(self.detections)
            except Exception as e:
                self.error = str(e)
                self.running = False
            time.sleep(0.1)  # at most about 10 checks per second

    def info(self):
        return {"running": self.running,
                "connected": self.frame is not None,
                "status": self.status,
                "detections": self.detections,
                "error": self.error}


worker = None


@live.route("/api/stream/start", methods=["POST"])
def stream_start():
    global worker
    url = ((request.get_json(silent=True) or {}).get("url") or "").strip()
    if not url:
        return jsonify({"error": "Stream URL is required"}), 400
    try:
        get_model()  # fail early if the model is missing
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    if worker:
        worker.stop()
    worker = StreamWorker(url)
    return jsonify({"started": True})


@live.route("/api/stream/stop", methods=["POST"])
def stream_stop():
    global worker
    if worker:
        worker.stop()
        worker = None
    return jsonify({"stopped": True})


@live.route("/api/stream/status")
def stream_status():
    current = worker
    if current is None:
        return jsonify({"running": False, "connected": False, "status": "clear",
                        "detections": [], "error": None})
    return jsonify(current.info())


@live.route("/api/stream/feed")
def stream_feed():
    current = worker

    def generate():
        while current and current.running:
            if current.frame is not None:
                image = to_jpeg(draw(current.frame, current.detections))
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
