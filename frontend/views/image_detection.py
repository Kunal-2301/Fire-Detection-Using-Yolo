import base64
from datetime import datetime
from pathlib import Path

import streamlit as st

from detector.common import EngineError
from frontend.components.alerts import render_detection_status, show_error, show_model_warning
from frontend.components.metrics import render_detections_table
from frontend.state import get_engine

RESULT_KEY = "image_detection_result"


def _run_detection(uploaded):
    with st.spinner("Running detection..."):
        try:
            result = get_engine().detect_image(uploaded.getvalue())
        except EngineError as error:
            st.session_state.pop(RESULT_KEY, None)
            show_error(error)
            return
    # keep the result so it survives reruns, e.g. clicking the download button
    st.session_state[RESULT_KEY] = {"file_id": uploaded.file_id, "name": uploaded.name, "data": result}


def render():
    st.title("Image Detection")
    st.caption("Upload a JPG, JPEG or PNG image to check it for fire and smoke.")
    show_model_warning(get_engine().model_status())

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.session_state.pop(RESULT_KEY, None)
        return

    if st.button("Detect fire and smoke", type="primary", icon=":material/search:"):
        _run_detection(uploaded)

    stored = st.session_state.get(RESULT_KEY)
    original_col, processed_col = st.columns(2)
    with original_col:
        st.markdown("**Original image**")
        st.image(uploaded.getvalue(), width="stretch")

    if not stored or stored["file_id"] != uploaded.file_id:
        processed_col.info("Press **Detect** to analyse this image.")
        return

    result = stored["data"]
    processed = base64.b64decode(result["processed_image_base64"])
    with processed_col:
        st.markdown("**Processed image**")
        st.image(processed, width="stretch")

    render_detection_status(result["detected"], result["detections"])
    found_col, time_col, size_col = st.columns(3)
    found_col.metric("Objects found", len(result["detections"]))
    time_col.metric("Inference time", f"{result['inference_ms']:.0f} ms")
    size_col.metric("Image size", f"{result['image_width']}x{result['image_height']}")

    if result["detections"]:
        st.markdown("**Detections**")
        render_detections_table(result["detections"])
    if result["incident_ids"]:
        st.caption(f"Logged incidents: {', '.join(result['incident_ids'])}")

    st.download_button("Download processed image", data=processed, icon=":material/download:", mime="image/jpeg",
                       file_name=f"{Path(stored['name']).stem}_detected_{datetime.now():%Y%m%d_%H%M%S}.jpg",
                       on_click="ignore")
