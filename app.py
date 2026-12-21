from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="GoEmotions Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.gui import views
from src.gui.theme import apply_theme

apply_theme()
page = views.render_sidebar()

if page == views.PAGE_ANALYZER:
    views.render_analyzer()
elif page == views.PAGE_RESULTS:
    views.render_results()
else:
    views.render_batch()
