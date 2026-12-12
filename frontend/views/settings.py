import streamlit as st

from detector.common import EngineError
from frontend.components.alerts import play_alarm_sound, show_error
from frontend.state import get_engine


def _settings_form(runtime):
    """Draw the form and return the new values when Save is pressed."""
    with st.form("runtime_settings"):
        st.subheader("Detection")
        confidence = st.slider("Confidence threshold", 0.05, 0.99, float(runtime["confidence_threshold"]), 0.01,
                               help="Detections below this confidence are ignored. Higher means fewer false alarms but more missed fires.")
        iou = st.slider("NMS IoU threshold", 0.10, 0.95, float(runtime["iou_threshold"]), 0.05,
                        help="Overlap above which two boxes are treated as the same object.")
        max_fps = st.number_input("Max detection FPS (per camera)", 0.5, 60.0, float(runtime["max_inference_fps"]), 0.5,
                                  help="How many frames per second YOLO analyses. Lower it if the CPU gets too busy.")

        st.subheader("Alarm")
        alarm_enabled = st.toggle("Alarm sound enabled", value=runtime["alarm_enabled"])
        alarm_cooldown = st.number_input("Alarm cooldown (seconds)", 0.0, 3600.0, float(runtime["alarm_cooldown_seconds"]), 5.0,
                                         help="Minimum time between two alarms of the same camera.")

        st.subheader("Incident logging")
        logging_enabled = st.toggle("Log incidents to Excel", value=runtime["incident_logging_enabled"])
        save_evidence = st.toggle("Save evidence images", value=runtime["save_evidence_images"])
        incident_cooldown = st.number_input("Incident cooldown (seconds)", 0.0, 3600.0,
                                            float(runtime["incident_cooldown_seconds"]), 5.0,
                                            help="A class must be absent this long before it is logged as a new incident.")

        st.subheader("RTSP reconnection")
        reconnect_delay = st.number_input("Reconnect delay (seconds)", 0.5, 300.0,
                                          float(runtime["rtsp_reconnect_delay_seconds"]), 0.5)
        max_attempts = st.number_input("Max reconnect attempts (0 = forever)", 0, 1000,
                                       int(runtime["rtsp_max_reconnect_attempts"]), 1)

        if not st.form_submit_button("Save settings", type="primary", icon=":material/save:"):
            return None
    return {
        "confidence_threshold": confidence,
        "iou_threshold": iou,
        "max_inference_fps": max_fps,
        "alarm_enabled": alarm_enabled,
        "alarm_cooldown_seconds": alarm_cooldown,
        "incident_logging_enabled": logging_enabled,
        "save_evidence_images": save_evidence,
        "incident_cooldown_seconds": incident_cooldown,
        "rtsp_reconnect_delay_seconds": reconnect_delay,
        "rtsp_max_reconnect_attempts": int(max_attempts),
    }


def _model_section(engine):
    st.subheader("Model")
    info = engine.model_info()
    if info["loaded"]:
        st.success(f"Loaded **{info['weights_path']}** on **{info['device']}**. "
                   f"Classes: {', '.join(info['class_names'])}", icon=":material/neurology:")
    else:
        st.warning(info["message"], icon=":material/neurology:")
    if st.button("Reload model", icon=":material/refresh:", help="Use after copying a new best.pt into the model/ folder"):
        with st.spinner("Loading weights..."):
            status = engine.reload_model()
        (st.success if status["loaded"] else st.warning)(status["message"])


def render():
    engine = get_engine()
    st.title("Settings")

    changes = _settings_form(engine.settings.get())
    if changes is not None:
        try:
            engine.settings.update(changes)
            st.success("Settings saved. They apply immediately, including to running cameras.")
        except EngineError as error:
            show_error(error)

    if st.button("Reset to defaults", icon=":material/restart_alt:"):
        engine.settings.reset()
        st.rerun()

    st.divider()
    _model_section(engine)

    st.divider()
    st.subheader("Alarm test")
    st.caption("Plays the alarm sound in this browser. If you hear nothing, allow sound for this site.")
    if st.button("Play test alarm", icon=":material/volume_up:"):
        play_alarm_sound()

    st.divider()
    st.subheader("Static settings (from .env, restart Streamlit to change)")
    static = engine.static_config()
    st.dataframe({"Setting": list(static), "Value": [str(value) for value in static.values()]}, hide_index=True)
