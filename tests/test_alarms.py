from detector.alarms import MUTED, TRIGGERED, AlarmCenter
from detector.settings import SettingsStore

FIRE = [{"class": "Fire", "confidence": 0.9, "bbox": [0, 0, 1, 1]}]


def make(tmp_path, **overrides):
    settings = SettingsStore(tmp_path / "settings.json")
    settings.update(overrides)
    return AlarmCenter(settings)


def test_alarm_is_triggered(tmp_path):
    alarm = make(tmp_path).raise_alarm("Webcam", "webcam", FIRE)
    assert alarm["status"] == TRIGGERED
    assert alarm["classes"] == ["Fire"]


def test_alarm_is_muted_when_disabled(tmp_path):
    assert make(tmp_path, alarm_enabled=False).raise_alarm("Webcam", "webcam", FIRE)["status"] == MUTED


def test_second_alarm_on_same_camera_is_suppressed(tmp_path):
    alarms = make(tmp_path, alarm_cooldown_seconds=60)
    assert alarms.raise_alarm("RTSP", "cam-1", FIRE) is not None
    assert alarms.raise_alarm("RTSP", "cam-1", FIRE) is None
    assert alarms.raise_alarm("RTSP", "cam-2", FIRE) is not None


def test_latest_for_camera(tmp_path):
    alarms = make(tmp_path, alarm_cooldown_seconds=0)
    alarms.raise_alarm("RTSP", "cam-1", FIRE)
    alarms.raise_alarm("RTSP", "cam-2", FIRE)
    assert alarms.latest()["camera_id"] == "cam-2"
    assert alarms.latest_for_camera("cam-1")["camera_id"] == "cam-1"
    assert alarms.latest_for_camera("missing") is None
