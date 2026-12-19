"""26RP01265 JEAN LUC — UNSUPERVISED MACHINE LEARNING.

Choose a project card, test the trained model, then go back to choose the other project.
"""

import streamlit as st

from utils.constants import APP_TITLE
from utils.testing import render_isoko_tester, render_water_tester
from utils.ui import apply_page_style, hero, project_card

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_page_style()

if "selected_project" not in st.session_state:
    st.session_state.selected_project = None

project = st.session_state.selected_project

if project is None:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(160deg, #CA8A04 0%, #F3E1A0 42%, #A16207 100%) !important;
            }
            [data-testid="stHeader"] {
                background: linear-gradient(160deg, #CA8A04 0%, #F3E1A0 100%) !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    hero(APP_TITLE)
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True, key="choice_isoko"):
            project_card("1", "Project 1", "Isoko Customer Segmentation", "K-Means · 4 customer groups")
            if st.button("Open Project 1", key="open_isoko", width="stretch"):
                st.session_state.selected_project = "isoko"
                st.rerun()
    with right:
        with st.container(border=True, key="choice_water"):
            project_card("2", "Project 2", "Water Service Area Clustering", "K-Means · 3 service groups")
            if st.button("Open Project 2", key="open_water", width="stretch"):
                st.session_state.selected_project = "water"
                st.rerun()
else:
    top_left, top_right = st.columns([1, 5])
    with top_left:
        if st.button("Back", key="back_to_projects", width="stretch"):
            st.session_state.selected_project = None
            st.rerun()
    with top_right:
        title = (
            "Project 1 · Isoko Customer Segmentation"
            if project == "isoko"
            else "Project 2 · Water Service Area Clustering"
        )
        st.markdown(f"<div class='project-heading'>{title}</div>", unsafe_allow_html=True)

    if project == "isoko":
        render_isoko_tester()
    else:
        render_water_tester()
