import streamlit as st

from detector.common import EngineError
from frontend.components.alerts import show_error, show_model_warning
from frontend.components.live_view import render_live_camera
from frontend.state import get_engine

WEBCAM_ID = "webcam"


def render():
    engine = get_engine()
    st.title("Webcam Detection")
    st.caption("The webcam is opened with OpenCV on the computer running this app. YOLO analyses the newest "
               "frames in a background thread while the picture keeps refreshing.")
    show_model_warning(engine.model_status())

    is_active = any(status["camera_id"] == WEBCAM_ID for status in engine.camera_statuses())
    index_col, start_col, stop_col = st.columns([2, 1, 1], vertical_alignment="bottom")
    camera_index = index_col.number_input(
        "Camera index", min_value=0, max_value=10, value=engine.static_config()["camera_index"], disabled=is_active,
        help="0 = built-in camera. Try 1, 2... for external USB cameras.")

    if start_col.button("Start webcam", type="primary", icon=":material/play_arrow:", disabled=is_active, width="stretch"):
        try:
            engine.start_webcam(int(camera_index), WEBCAM_ID)
            st.rerun()
        except EngineError as error:
            show_error(error)
    if stop_col.button("Stop webcam", icon=":material/stop:", disabled=not is_active, width="stretch"):
        engine.stop(WEBCAM_ID)
        st.rerun()

    if is_active:
        render_live_camera(WEBCAM_ID)
        return

    st.info("Webcam is stopped. Press **Start webcam** to begin live detection.")
    with st.expander("Camera not working on macOS?"):
        st.markdown(
            "- Allow camera access for the app that started Streamlit (Terminal, iTerm or VS Code) under "
            "**System Settings > Privacy & Security > Camera**, then restart Streamlit.\n"
            "- Close other apps that use the camera (Zoom, FaceTime, Photo Booth)."
        )
