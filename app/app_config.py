
import streamlit as st

APP_TITLE = "Medical Insurance Cost Prediction"

APP_ICON = "🏥"

LAYOUT = "wide"

INITIAL_SIDEBAR_STATE = "expanded"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=LAYOUT,
    initial_sidebar_state=INITIAL_SIDEBAR_STATE
)
