from detector.common import best_per_class, mask_url, to_ui_detections


def test_mask_url_hides_credentials():
    assert mask_url("rtsp://admin:secret@192.168.1.10:554/stream1") == "rtsp://***@192.168.1.10:554/stream1"


def test_mask_url_leaves_plain_urls_alone():
    assert mask_url("rtsp://192.168.1.10/stream1") == "rtsp://192.168.1.10/stream1"


def test_best_per_class_keeps_highest_confidence():
    detections = [
        {"class": "Fire", "confidence": 0.5, "bbox": [0, 0, 1, 1]},
        {"class": "Fire", "confidence": 0.9, "bbox": [2, 2, 3, 3]},
        {"class": "Smoke", "confidence": 0.4, "bbox": [4, 4, 5, 5]},
    ]
    best = {d["class"]: d["confidence"] for d in best_per_class(detections)}
    assert best == {"Fire": 0.9, "Smoke": 0.4}


def test_to_ui_detections_renames_fields():
    raw = [{"label": "fire", "confidence": 0.8, "box": [1, 2, 3, 4]}]
    assert to_ui_detections(raw) == [{"class": "Fire", "confidence": 0.8, "bbox": [1, 2, 3, 4]}]
