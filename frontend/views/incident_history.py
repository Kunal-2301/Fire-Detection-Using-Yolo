from datetime import date, datetime

import pandas as pd
import streamlit as st

from detector.common import EngineError
from frontend.components.alerts import show_error
from frontend.components.metrics import CONFIDENCE_COLUMN, incidents_to_dataframe
from frontend.state import get_engine


def _apply_filters(frame):
    dates = pd.to_datetime(frame["Date"]).dt.date
    first_day, last_day = dates.min(), dates.max()

    date_col, class_col, source_col = st.columns(3)
    date_range = date_col.date_input("Date range", value=(first_day, last_day), min_value=first_day, max_value=last_day)
    classes = class_col.multiselect("Detection class", sorted(frame["Class"].unique()))
    sources = source_col.multiselect("Detection source", sorted(frame["Source"].unique()))

    search_col, confidence_col = st.columns([2, 1])
    search = search_col.text_input("Search (incident ID or camera ID)", placeholder="e.g. INC-2026 or rtsp-cam-01")
    min_confidence = confidence_col.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)

    mask = frame["Confidence"] >= min_confidence
    if isinstance(date_range, tuple) and len(date_range) == 2:  # one date only while the user is still picking
        start, end = date_range
        mask &= (dates >= start) & (dates <= end)
    if classes:
        mask &= frame["Class"].isin(classes)
    if sources:
        mask &= frame["Source"].isin(sources)
    if search:
        text = search.strip().lower()
        in_id = frame["Incident ID"].str.lower().str.contains(text, regex=False)
        in_camera = frame["Camera ID"].fillna("").str.lower().str.contains(text, regex=False)
        mask &= in_id | in_camera
    return frame[mask]


def _render_evidence_viewer(filtered):
    with_evidence = filtered[filtered["Evidence Image"].fillna("") != ""]
    if with_evidence.empty:
        st.caption("No evidence images for the selected incidents (enable them in Settings).")
        return
    labels = {
        row["Incident ID"]: f"{row['Incident ID']} - {row['Class']} {row['Confidence']:.0%} ({row['Source']})"
        for _, row in with_evidence.iterrows()
    }
    incident_id = st.selectbox("Incident", list(labels), format_func=labels.get)
    try:
        st.image(get_engine().incidents.evidence_bytes(incident_id), caption=labels[incident_id], width="stretch")
    except EngineError as error:
        st.warning(f"Evidence image not available: {error}")


def render():
    engine = get_engine()
    st.title("Incident History")
    st.caption("Every confirmed incident is stored in logs/fire_incidents.xlsx.")

    try:
        incidents = engine.incidents.query()
        excel = engine.incidents.export_bytes()
    except (EngineError, OSError) as error:
        show_error(error)
        return

    st.download_button("Download Excel report", data=excel, icon=":material/download:", on_click="ignore",
                       file_name=f"fire_incidents_{date.today():%Y%m%d}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if not incidents:
        st.info("No incidents logged yet.")
        return

    frame = incidents_to_dataframe(incidents)
    filtered = _apply_filters(frame)
    st.markdown(f"**{len(filtered)}** of {len(frame)} incidents  ·  updated {datetime.now():%H:%M:%S}")
    st.dataframe(filtered, hide_index=True, column_config=CONFIDENCE_COLUMN)

    with st.expander("Evidence images"):
        _render_evidence_viewer(filtered)
