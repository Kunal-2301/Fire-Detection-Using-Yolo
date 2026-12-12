import pandas as pd
import streamlit as st

INCIDENT_COLUMNS = {
    "incident_id": "Incident ID",
    "date": "Date",
    "time": "Time",
    "detection_source": "Source",
    "camera_id": "Camera ID",
    "detection_class": "Class",
    "confidence_score": "Confidence",
    "bounding_box": "Bounding Box",
    "alert_status": "Alert Status",
    "image_path": "Evidence Image",
}

CONFIDENCE_COLUMN = {
    "Confidence": st.column_config.ProgressColumn("Confidence", format="percent", min_value=0.0, max_value=1.0),
}


def render_system_metrics(model_loaded, active_cameras, alarm_enabled):
    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "Loaded" if model_loaded else "Not loaded", border=True)
    col2.metric("Active cameras", active_cameras, border=True)
    col3.metric("Alarm sound", "Enabled" if alarm_enabled else "Muted", border=True)


def render_incident_metrics(stats):
    latest = stats["latest_incident"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total incidents", stats["total_incidents"], border=True)
    col2.metric("Fire incidents", stats["fire_incidents"], border=True)
    col3.metric("Smoke incidents", stats["smoke_incidents"], border=True)
    col4.metric("Latest incident", latest["time"] if latest else "-",
                help=f"{latest['date']}: {latest['detection_class']} via {latest['detection_source']}" if latest else None,
                border=True)


def incidents_to_dataframe(incidents):
    frame = pd.DataFrame(incidents, columns=list(INCIDENT_COLUMNS))
    if not frame.empty:
        frame["bounding_box"] = frame["bounding_box"].apply(lambda box: str(list(box)))
    return frame.rename(columns=INCIDENT_COLUMNS)


def render_detections_table(detections):
    if not detections:
        return
    table = pd.DataFrame([
        {"Class": d["class"], "Confidence": d["confidence"], "Bounding box [x1, y1, x2, y2]": str(d["bbox"])}
        for d in detections
    ])
    st.dataframe(table, hide_index=True, column_config=CONFIDENCE_COLUMN)
