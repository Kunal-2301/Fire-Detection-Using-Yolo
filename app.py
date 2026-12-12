import streamlit as st

from frontend.components.sidebar import render_sidebar
from frontend.views import dashboard, image_detection, incident_history, rtsp_camera, settings, webcam_detection

st.set_page_config(page_title="Early Fire Detection", page_icon=":material/local_fire_department:", layout="wide")

# The page modules live in views/ because Streamlit treats a folder named pages/ specially.
pages = [
    st.Page(dashboard.render, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
    st.Page(image_detection.render, title="Image Detection", icon=":material/image:", url_path="image-detection"),
    st.Page(webcam_detection.render, title="Webcam Detection", icon=":material/videocam:", url_path="webcam"),
    st.Page(rtsp_camera.render, title="RTSP Camera", icon=":material/cell_tower:", url_path="rtsp-camera"),
    st.Page(incident_history.render, title="Incident History", icon=":material/history:", url_path="incidents"),
    st.Page(settings.render, title="Settings", icon=":material/settings:", url_path="settings"),
]

page = st.navigation(pages)
render_sidebar()
page.run()
