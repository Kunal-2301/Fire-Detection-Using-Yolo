import pandas as pd
import streamlit as st

from frontend.components.alerts import show_model_warning
from frontend.components.metrics import (
    CONFIDENCE_COLUMN,
    incidents_to_dataframe,
    render_incident_metrics,
    render_system_metrics,
)
from frontend.state import get_engine

RECENT_INCIDENTS = 10


def render():
    engine = get_engine()
    st.title("Dashboard")
    st.caption("Overview of the fire and smoke detection system.")

    model = engine.model_status()
    render_system_metrics(model["loaded"], engine.active_camera_count(), engine.settings.get()["alarm_enabled"])
    show_model_warning(model)

    stats = engine.incidents.stats()
    st.subheader("Incidents")
    render_incident_metrics(stats)

    per_day_col, per_source_col = st.columns([2, 1])
    with per_day_col:
        st.markdown("**Incidents per day**")
        if stats["by_date"]:
            per_day = pd.DataFrame({"Date": list(stats["by_date"]), "Incidents": list(stats["by_date"].values())})
            st.bar_chart(per_day, x="Date", y="Incidents", color="#E4572E")
        else:
            st.caption("No incidents logged yet.")
    with per_source_col:
        st.markdown("**Incidents by source**")
        if stats["by_source"]:
            per_source = pd.DataFrame({"Source": list(stats["by_source"]), "Incidents": list(stats["by_source"].values())})
            st.bar_chart(per_source, x="Source", y="Incidents", color="#F39C12")
        else:
            st.caption("No incidents logged yet.")

    latest = stats["latest_incident"]
    if latest:
        st.markdown("**Latest incident**")
        camera = f" / {latest['camera_id']}" if latest["camera_id"] else ""
        st.info(f"**{latest['detection_class']}** ({latest['confidence_score']:.0%}) - {latest['detection_source']}{camera} - "
                f"{latest['date']} {latest['time']} - {latest['alert_status']} - `{latest['incident_id']}`",
                icon=":material/local_fire_department:")

    st.subheader("Active cameras")
    cameras = engine.camera_statuses()
    if cameras:
        columns = ["camera_id", "source_type", "source", "state", "processing_fps", "frames_processed"]
        st.dataframe(pd.DataFrame(cameras)[columns], hide_index=True)
    else:
        st.caption("No camera running. Start one from the Webcam Detection or RTSP Camera page.")

    st.subheader(f"Recent incidents (last {RECENT_INCIDENTS})")
    recent = engine.incidents.query(limit=RECENT_INCIDENTS)
    if recent:
        st.dataframe(incidents_to_dataframe(recent), hide_index=True, column_config=CONFIDENCE_COLUMN)
    else:
        st.caption("No incidents yet.")
