import numpy as np
import pytest

from detector import incidents as incidents_module
from detector.common import EngineError
from detector.incidents import IncidentLog, IncidentTracker

FIRE = {"class": "Fire", "confidence": 0.9, "bbox": [1, 2, 30, 40]}
SMOKE = {"class": "Smoke", "confidence": 0.6, "bbox": [5, 6, 70, 80]}


@pytest.fixture
def log(tmp_path):
    return IncidentLog(tmp_path / "incidents.xlsx", tmp_path / "evidence")


def test_continuous_fire_is_one_incident(monkeypatch):
    clock = iter([0.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(incidents_module.time, "monotonic", lambda: next(clock))
    tracker = IncidentTracker()
    results = [tracker.new_incidents("cam", [FIRE], cooldown=60) for _ in range(4)]
    assert [len(r) for r in results] == [1, 0, 0, 0]


def test_fire_after_cooldown_is_a_new_incident(monkeypatch):
    clock = iter([0.0, 100.0])
    monkeypatch.setattr(incidents_module.time, "monotonic", lambda: next(clock))
    tracker = IncidentTracker()
    assert len(tracker.new_incidents("cam", [FIRE], cooldown=60)) == 1
    assert len(tracker.new_incidents("cam", [FIRE], cooldown=60)) == 1


def test_cameras_are_tracked_separately():
    tracker = IncidentTracker()
    assert len(tracker.new_incidents("cam-1", [FIRE], cooldown=60)) == 1
    assert len(tracker.new_incidents("cam-2", [FIRE], cooldown=60)) == 1


def test_log_and_read_back(log):
    ids = log.log("Webcam", "webcam", [FIRE, SMOKE], "Alarm Triggered", None)
    assert len(ids) == 2
    stored = {i["detection_class"]: i for i in log.query()}
    assert stored["Fire"]["bounding_box"] == [1, 2, 30, 40]
    assert stored["Fire"]["confidence_score"] == 0.9
    assert stored["Smoke"]["camera_id"] == "webcam"


def test_stats_and_filters(log):
    log.log("Image", None, [FIRE], "Alarm Triggered", None)
    log.log("RTSP", "cam-1", [SMOKE], "Muted", None)
    stats = log.stats()
    assert (stats["total_incidents"], stats["fire_incidents"], stats["smoke_incidents"]) == (2, 1, 1)
    assert stats["by_source"] == {"Image": 1, "RTSP": 1}
    assert [i["detection_class"] for i in log.query(source="rtsp")] == ["Smoke"]
    assert len(log.query(limit=1)) == 1


def test_evidence_roundtrip(log):
    path = log.save_evidence(np.zeros((20, 20, 3), np.uint8), "Image", None, ["Fire"])
    (incident_id,) = log.log("Image", None, [FIRE], "Alarm Triggered", path)
    assert log.evidence_bytes(incident_id).startswith(b"\xff\xd8")  # JPEG header


def test_evidence_outside_the_evidence_folder_is_refused(log, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (incident_id,) = log.log("Image", None, [FIRE], "Alarm Triggered", str(secret))
    with pytest.raises(EngineError):
        log.evidence_bytes(incident_id)


def test_export_is_an_xlsx_file(log):
    assert log.export_bytes().startswith(b"PK")
