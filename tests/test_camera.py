import time

import cv2
import numpy as np
import pytest

from detector.alarms import AlarmCenter
from detector.camera import CameraWorker
from detector.common import SOURCE_RTSP
from detector.settings import SettingsStore


class FakeEngine:
    """Stands in for Engine so the worker can run without a model."""

    def __init__(self, tmp_path):
        self.settings = SettingsStore(tmp_path / "settings.json")
        self.settings.update({"max_inference_fps": 60, "rtsp_max_reconnect_attempts": 1,
                              "rtsp_reconnect_delay_seconds": 0.5})
        self.alarms = AlarmCenter(self.settings)
        self.registered = []

    def infer(self, frame):
        return [{"label": "fire", "confidence": 0.9, "box": [1, 1, 20, 20]}], 1.0

    def register(self, source, camera_id, detections, annotated):
        self.registered.append((source, camera_id, detections))


def wait_for(condition, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(60):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()
    return str(path)


def test_video_file_is_analysed_and_confirmed_fire_is_registered(tmp_path, video):
    engine = FakeEngine(tmp_path)
    worker = CameraWorker(engine, "clip", SOURCE_RTSP, video)
    assert wait_for(lambda: worker.state == "stopped")
    assert worker.last_error == "Video file finished."
    assert worker.frames_processed > 0
    assert engine.registered, "fire seen in enough frames should be registered"
    source, camera_id, detections = engine.registered[0]
    assert (source, camera_id, detections[0]["class"]) == (SOURCE_RTSP, "clip", "Fire")
    worker.stop()


def test_unreachable_stream_ends_in_an_error_state(tmp_path):
    worker = CameraWorker(FakeEngine(tmp_path), "bad", SOURCE_RTSP, "rtsp://user:pw@127.0.0.1:1/x", "tcp")
    assert wait_for(lambda: worker.state == "error", timeout=30)
    assert "Gave up" in worker.last_error
    assert "pw" not in worker.status()["source"]
    worker.stop()


def test_jpeg_is_none_before_the_first_frame(tmp_path):
    worker = CameraWorker(FakeEngine(tmp_path), "x", SOURCE_RTSP, "rtsp://127.0.0.1:1/x", "tcp")
    assert worker.jpeg() is None
    worker.stop()
