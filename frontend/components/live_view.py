import streamlit as st

from detector.common import EngineError
from frontend.components.alerts import render_alarm_info, render_detection_status, top_confidence
from frontend.components.metrics import render_detections_table
from frontend.state import get_engine

VIDEO_REFRESH_SECONDS = 0.2
INFO_REFRESH_SECONDS = 1.0
GRID_INFO_REFRESH_SECONDS = 1.5
GRID_VIDEO_WIDTH = 640

STATE_LABELS = {
    "starting": ":orange[Connecting]",
    "connected": ":green[Connected]",
    "reconnecting": ":orange[Reconnecting]",
    "error": ":red[Error]",
    "stopped": ":gray[Stopped]",
}


@st.fragment(run_every=VIDEO_REFRESH_SECONDS)
def render_video(camera_id, max_width=960):
    """The newest frame of a camera. Only this fragment re-runs, not the page."""
    try:
        frame = get_engine().camera(camera_id).jpeg(max_width)
    except EngineError:
        st.caption(f"**{camera_id}**: not running")
        return
    if frame is None:
        st.caption("Waiting for the first frame...")
    else:
        st.image(frame, width="stretch")


def render_connection_state(status):
    st.markdown(f"**Status:** {STATE_LABELS.get(status['state'], status['state'])}")
    caption = f"Source: {status['source']}"
    if status["transport_mode"]:
        caption += f"  ·  Transport: {(status['transport'] or '-').upper()} (mode: {status['transport_mode']})"
    st.caption(caption)
    if status["state"] == "reconnecting":
        st.warning(f"{status['last_error']} Attempt {status['reconnect_attempts']}.", icon=":material/sync:")
    elif status["state"] == "error":
        st.error(status["last_error"] or "Camera error", icon=":material/error:")


@st.fragment(run_every=INFO_REFRESH_SECONDS)
def live_info(camera_id):
    try:
        result = get_engine().camera(camera_id).result()
    except EngineError as error:
        st.info(str(error))
        return

    status = result["status"]
    render_connection_state(status)
    capture_col, detect_col = st.columns(2)
    capture_col.metric("Video FPS", f"{status['capture_fps']:.1f}", help="Frames per second from the camera")
    detect_col.metric("Detection FPS", f"{status['processing_fps']:.1f}",
                      help="Frames per second analysed by YOLO (limited by 'Max detection FPS' in Settings)")
    if status["state"] == "connected":
        render_detection_status(result["detected"], result["detections"])
        render_detections_table(result["detections"])
    render_alarm_info(result["last_alarm"])


def render_live_camera(camera_id):
    video_col, info_col = st.columns([3, 2])
    with video_col:
        render_video(camera_id)
        st.caption("The picture refreshes about 5 times per second; boxes update at the detection rate.")
    with info_col:
        live_info(camera_id)


@st.fragment(run_every=GRID_INFO_REFRESH_SECONDS)
def grid_badge(camera_id):
    try:
        result = get_engine().camera(camera_id).result()
    except EngineError:
        st.caption(f"**{camera_id}**: not running")
        return
    status = result["status"]
    line = (f"**{camera_id}** · {STATE_LABELS.get(status['state'], status['state'])} · "
            f"video {status['capture_fps']:.0f} / detect {status['processing_fps']:.1f} FPS")
    if status["transport"]:
        line += f" · {status['transport'].upper()}"
    st.markdown(line)
    if result["detected"]:
        found = ", ".join(f"{name} {conf:.0%}" for name, conf in top_confidence(result["detections"]).items())
        st.error(found, icon=":material/local_fire_department:")
    elif status["state"] == "error":
        st.error(status["last_error"] or "Camera error", icon=":material/error:")


def render_camera_grid(statuses, columns=2):
    for start in range(0, len(statuses), columns):
        row = statuses[start:start + columns]
        for column, status in zip(st.columns(columns), row):
            with column:
                render_video(status["camera_id"], GRID_VIDEO_WIDTH)
                grid_badge(status["camera_id"])
