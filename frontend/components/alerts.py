from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import streamlit as st

from detector.alarms import TRIGGERED
from frontend.state import get_engine

ALARM_SOUND = Path(__file__).resolve().parents[1] / "assets" / "alarm.wav"
ALARM_POLL_SECONDS = 2
RECENT_ALARM_WINDOW = timedelta(seconds=60)


@lru_cache(maxsize=1)
def load_alarm_sound():
    try:
        return ALARM_SOUND.read_bytes()
    except OSError:
        return None


def play_alarm_sound():
    """Play the alarm in the user's browser (not on the server)."""
    sound = load_alarm_sound()
    if sound is None:
        st.warning("Alarm sound not found: frontend/assets/alarm.wav")
        return
    st.audio(sound, format="audio/wav", autoplay=True)


def show_error(error):
    st.error(str(error), icon=":material/error:")


def show_model_warning(model_status):
    if not model_status["loaded"]:
        st.warning(f"**Model not loaded, detection is disabled.**\n\n{model_status['message']}",
                   icon=":material/neurology:")


def top_confidence(detections):
    best = {}
    for d in detections:
        best[d["class"]] = max(best.get(d["class"], 0.0), d["confidence"])
    return best


def render_detection_status(detected, detections):
    if detected:
        summary = ", ".join(f"**{name}** {conf:.0%}" for name, conf in top_confidence(detections).items())
        st.error(f"Fire or smoke detected: {summary}", icon=":material/local_fire_department:")
    else:
        st.success("No fire or smoke detected", icon=":material/check_circle:")


def render_alarm_info(alarm):
    if not alarm:
        st.caption("No alarm raised for this camera yet.")
        return
    moment = datetime.fromisoformat(alarm["timestamp"])
    icon = ":material/notifications_active:" if alarm["status"] == TRIGGERED else ":material/notifications_off:"
    st.warning(f"Last alarm: **{', '.join(alarm['classes'])}** ({alarm['max_confidence']:.0%}) "
               f"at {moment:%H:%M:%S}, {alarm['status']}", icon=icon)


@st.fragment(run_every=ALARM_POLL_SECONDS)
def alarm_watcher():
    """Runs on every page. Plays the sound once for each new alarm."""
    state = st.session_state
    if "alarm_session_start" not in state:
        state.alarm_session_start = datetime.now()  # alarms from before this tab opened stay silent
        state.last_alarm_id = None

    alarm = get_engine().alarms.latest()
    if not alarm:
        return

    alarm_time = datetime.fromisoformat(alarm["timestamp"])
    if alarm["alarm_id"] != state.last_alarm_id and alarm_time >= state.alarm_session_start:
        state.last_alarm_id = alarm["alarm_id"]
        st.toast(f"{', '.join(alarm['classes'])} detected ({alarm['source']})", icon=":material/warning:")
        if alarm["status"] == TRIGGERED:
            play_alarm_sound()

    if datetime.now() - alarm_time < RECENT_ALARM_WINDOW:
        camera = f" / {alarm['camera_id']}" if alarm.get("camera_id") else ""
        st.error(f"**{', '.join(alarm['classes'])}** {alarm['max_confidence']:.0%}\n\n"
                 f"{alarm['source']}{camera} at {alarm_time:%H:%M:%S}\n\n{alarm['status']}",
                 icon=":material/warning:")
