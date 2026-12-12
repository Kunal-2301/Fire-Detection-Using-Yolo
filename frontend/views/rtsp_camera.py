import pandas as pd
import streamlit as st

from detector.common import CAMERA_ID_PATTERN, SOURCE_RTSP, EngineError
from frontend.components.alerts import show_error, show_model_warning
from frontend.components.live_view import render_camera_grid, render_live_camera
from frontend.state import get_engine

TRANSPORT_LABELS = {
    "auto": "Auto - UDP first, falls back to TCP",
    "udp": "UDP - lowest latency (may show artefacts on bad networks)",
    "tcp": "TCP - most reliable",
}
VIEW_SINGLE, VIEW_GRID = "Single camera", "All cameras"


def _connect_form(engine):
    static = engine.static_config()
    default_transport = static["rtsp_transport"] if static["rtsp_transport"] in TRANSPORT_LABELS else "auto"

    with st.form("rtsp_connect"):
        id_col, url_col = st.columns([1, 3])
        camera_id = id_col.text_input("Camera ID", value="rtsp-cam-01", help="Letters, digits, - and _ only")
        url = url_col.text_input(
            "RTSP URL", type="password", placeholder="rtsp://username:password@192.168.1.100:554/stream1",
            help="Also accepts http(s) streams or a local video file path for testing.")
        transport_col, env_col = st.columns([3, 2], vertical_alignment="bottom")
        transport = transport_col.selectbox(
            "Transport", list(TRANSPORT_LABELS), index=list(TRANSPORT_LABELS).index(default_transport),
            format_func=TRANSPORT_LABELS.get,
            help="How the video packets travel. UDP has the lowest delay; TCP never loses packets.")
        use_env_url = env_col.checkbox("Use RTSP_URL from .env", value=True) if static["rtsp_url_configured"] else False
        connect = st.form_submit_button("Connect", type="primary", icon=":material/link:")

    if not connect:
        return
    if not CAMERA_ID_PATTERN.match(camera_id):
        st.error("Camera ID may only contain letters, digits, '-' and '_' (max 40 characters).")
    elif not url and not use_env_url:
        st.error("Enter an RTSP URL.")
    else:
        try:
            engine.start_rtsp(None if use_env_url and not url else url, camera_id, transport)
            st.session_state["rtsp_view_camera"] = camera_id
            st.rerun()
        except EngineError as error:
            show_error(error)


def render():
    engine = get_engine()
    st.title("RTSP Camera")
    st.caption("Connect IP cameras. Each stream is read in a background thread while YOLO analyses the newest "
               "frames, and streams reconnect automatically.")
    show_model_warning(engine.model_status())

    _connect_form(engine)
    cameras = [c for c in engine.camera_statuses() if c["source_type"] == SOURCE_RTSP]
    if not cameras:
        st.info("No RTSP camera connected.")
        return

    st.subheader(f"Connected cameras ({len(cameras)})")
    table = pd.DataFrame(cameras)
    table["transport"] = table["transport"].fillna("-").str.upper()
    st.dataframe(
        table[["camera_id", "source", "state", "transport", "capture_fps", "processing_fps", "reconnect_attempts"]],
        hide_index=True, column_config={"capture_fps": "video FPS", "processing_fps": "detection FPS"})

    mode_col, option_col, action_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    view = mode_col.segmented_control("View", [VIEW_SINGLE, VIEW_GRID], default=VIEW_SINGLE, key="rtsp_view_mode")
    camera_ids = [camera["camera_id"] for camera in cameras]

    if view == VIEW_GRID:
        columns = option_col.selectbox("Videos per row", [1, 2, 3, 4], index=1, key="rtsp_grid_columns")
        if action_col.button("Disconnect all", icon=":material/link_off:", width="stretch"):
            engine.stop(source_type=SOURCE_RTSP)
            st.rerun()
        render_camera_grid(cameras, columns)
        return

    default = st.session_state.get("rtsp_view_camera")
    selected = option_col.selectbox("Camera to view", camera_ids,
                                    index=camera_ids.index(default) if default in camera_ids else 0)
    if action_col.button("Disconnect", icon=":material/link_off:", width="stretch"):
        engine.stop(selected)
        st.rerun()
    render_live_camera(selected)
