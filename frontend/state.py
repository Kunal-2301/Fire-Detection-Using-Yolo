import streamlit as st

from detector.engine import Engine


@st.cache_resource(show_spinner="Loading the detection model...")
def get_engine():
    """One engine shared by every browser tab, so cameras and incidents are shared too."""
    engine = Engine()
    engine.model_status()  # load the weights now instead of on the first request
    return engine
