import streamlit as st

from frontend.components.alerts import alarm_watcher
from frontend.state import get_engine

ALARM_TOGGLE_KEY = "alarm_sound_toggle"


def _save_alarm_toggle():
    get_engine().settings.update({"alarm_enabled": st.session_state[ALARM_TOGGLE_KEY]})


def render_sidebar():
    engine = get_engine()
    with st.sidebar:
        st.markdown("### Early Fire Detection")
        model = ":green[Model loaded]" if engine.model_status()["loaded"] else ":orange[Model not loaded]"
        st.markdown(f"{model}  \nActive cameras: **{engine.active_camera_count()}**")

        # the same setting can be changed on the Settings page, so re-read it on every run
        st.session_state[ALARM_TOGGLE_KEY] = engine.settings.get()["alarm_enabled"]
        st.toggle("Alarm sound", key=ALARM_TOGGLE_KEY, on_change=_save_alarm_toggle,
                  help="Mute or unmute the alarm. Visual warnings and incident logging continue.")

        alarm_watcher()
        st.divider()
        st.caption("Demonstration project, not a certified fire-safety system.")
