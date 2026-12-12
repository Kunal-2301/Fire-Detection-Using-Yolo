import pytest

from detector.common import EngineError
from detector.settings import DEFAULTS, SettingsStore


def test_defaults_when_nothing_saved(tmp_path):
    assert SettingsStore(tmp_path / "settings.json").get() == DEFAULTS


def test_update_is_persisted(tmp_path):
    path = tmp_path / "settings.json"
    SettingsStore(path).update({"confidence_threshold": 0.6, "alarm_enabled": False})
    reloaded = SettingsStore(path).get()
    assert reloaded["confidence_threshold"] == 0.6
    assert reloaded["alarm_enabled"] is False


def test_unknown_setting_is_rejected(tmp_path):
    with pytest.raises(EngineError):
        SettingsStore(tmp_path / "settings.json").update({"nope": 1})


def test_reset_restores_defaults(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"max_inference_fps": 3})
    assert store.reset() == DEFAULTS
    assert not (tmp_path / "settings.json").exists()


def test_values_are_cast_to_the_default_type(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"rtsp_max_reconnect_attempts": 4.0})
    assert store.get()["rtsp_max_reconnect_attempts"] == 4
