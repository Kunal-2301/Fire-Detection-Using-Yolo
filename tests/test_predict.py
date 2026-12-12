import numpy as np

from detector.predict import AlarmFilter, draw


def fire():
    return [{"label": "fire", "confidence": 0.9, "box": [0, 0, 10, 10]}]


def test_single_frame_is_not_confirmed():
    alarm_filter = AlarmFilter(window=8, needed=5)
    assert alarm_filter.update(fire()) == set()


def test_label_confirmed_after_enough_frames():
    alarm_filter = AlarmFilter(window=8, needed=5)
    for _ in range(4):
        assert alarm_filter.update(fire()) == set()
    assert alarm_filter.update(fire()) == {"fire"}


def test_label_expires_when_it_disappears():
    alarm_filter = AlarmFilter(window=4, needed=3)
    for _ in range(4):
        alarm_filter.update(fire())
    for _ in range(2):
        confirmed = alarm_filter.update([])
    assert confirmed == set()


def test_draw_does_not_modify_the_input():
    frame = np.zeros((100, 100, 3), np.uint8)
    drawn = draw(frame, fire())
    assert frame.sum() == 0
    assert drawn.sum() > 0
