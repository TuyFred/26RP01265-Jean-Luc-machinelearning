"""Shared Streamlit layout helpers."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .stApp { background-color: #ECFDF3; }
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }
    [data-testid="stHeader"] {
        background: #ECFDF3 !important;
        height: 3.6rem;
    }
    [data-testid="stDecoration"] { display: none !important; }
    .block-container {
        padding-top: 4.8rem !important;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .trained-banner {
        background: #DCFCE7;
        border: 2px solid #15803D;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin: 0.4rem 0 1rem 0;
        color: #14532D;
    }
    .trained-banner .trained-kicker {
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .trained-banner .trained-title {
        font-size: clamp(1.2rem, 2.4vw, 1.6rem);
        font-weight: 800;
        line-height: 1.25;
        margin: 0;
    }
    .hero {
        background: linear-gradient(135deg, #854D0E 0%, #A16207 55%, #CA8A04 100%);
        color: #FFF8DC;
        padding: 1.6rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        color: #FFF8DC;
        margin: 0;
        font-size: clamp(1.15rem, 2.4vw, 1.85rem);
        line-height: 1.3;
    }
    .project-card {
        background: transparent;
        border: none;
        padding: 0.15rem 0.1rem 0.35rem 0.1rem;
        min-height: 148px;
        margin-bottom: 0.15rem;
    }
    .project-card-head {
        display: flex;
        align-items: flex-start;
        gap: 0.95rem;
    }
    .project-badge {
        flex: 0 0 3.15rem;
        width: 3.15rem;
        height: 3.15rem;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: 0.02em;
        color: #FFF8DC;
        background: #854D0E;
    }
    .project-card-2 .project-badge { background: #A16207; }
    .project-kicker {
        color: #854D0E;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-size: 0.82rem;
        margin-bottom: 0.28rem;
    }
    .project-card-2 .project-kicker { color: #A16207; }
    .project-card h2 {
        color: #1A2332;
        margin: 0;
        font-size: clamp(1.15rem, 2vw, 1.45rem);
        line-height: 1.3;
    }
    .project-meta {
        margin: 0.45rem 0 0 0;
        color: #6B4A12;
        font-size: 0.95rem;
        font-weight: 600;
    }
    .st-key-choice_isoko,
    .st-key-choice_water {
        background: #FFF8DC !important;
        border-radius: 20px !important;
        padding: 1.15rem 1.15rem 1.2rem 1.15rem !important;
        margin: 0 0 0.4rem 0 !important;
        box-shadow: 0 14px 28px rgba(88, 48, 8, 0.22) !important;
    }
    .st-key-choice_isoko { border: 2px solid #854D0E !important; border-left: 10px solid #854D0E !important; }
    .st-key-choice_water { border: 2px solid #A16207 !important; border-left: 10px solid #A16207 !important; }
    .test-head {
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin: 0 0 1rem 0;
    }
    .test-head .test-kicker {
        font-size: 0.8rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .test-head h3 {
        margin: 0 0 0.25rem 0;
        font-size: 1.35rem;
    }
    .test-head p {
        margin: 0;
        font-size: 0.98rem;
        color: #334155;
    }
    .test-model { background: #DCEBFA; border-left: 8px solid #1D4E89; }
    .test-model .test-kicker, .test-model h3 { color: #1D4E89; }
    .test-record { background: #D8F3EE; border-left: 8px solid #0F766E; }
    .test-record .test-kicker, .test-record h3 { color: #0F766E; }
    .test-csv { background: #FDE8D0; border-left: 8px solid #C2410C; }
    .test-csv .test-kicker, .test-csv h3 { color: #C2410C; }
    .result-box {
        background: #DCFCE7;
        border: 2px solid #15803D;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        margin: 0.9rem 0;
        color: #14532D;
        font-weight: 800;
        font-size: 1.05rem;
    }
    .project-heading {
        color: #0B1F3A;
        font-size: clamp(1.1rem, 2.2vw, 1.55rem);
        font-weight: 700;
        padding-top: 0.45rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #D5DEE8;
        border-radius: 12px;
        padding: 0.7rem 0.85rem;
        box-shadow: 0 2px 8px rgba(11, 31, 58, 0.05);
    }
    .st-key-panel_model,
    .st-key-panel_record,
    .st-key-panel_csv {
        background: #FFFFFF !important;
        border-radius: 16px !important;
        padding: 0.85rem 1rem 1.1rem 1rem !important;
        margin: 0 0 1.35rem 0 !important;
        box-shadow: 0 8px 22px rgba(11, 31, 58, 0.08) !important;
    }
    .st-key-panel_model { border: 2px solid #1D4E89 !important; }
    .st-key-panel_record { border: 2px solid #0F766E !important; }
    .st-key-panel_csv { border: 2px solid #C2410C !important; }
    .st-key-back_to_projects button {
        background: #111111 !important;
        color: #FFFFFF !important;
        border: 1px solid #111111 !important;
        font-weight: 800 !important;
        min-height: 2.7rem !important;
    }
    .st-key-back_to_projects button:hover {
        background: #000000 !important;
        border-color: #000000 !important;
        color: #FFFFFF !important;
    }
    .st-key-open_isoko button {
        background: #854D0E !important;
        color: #FFF8DC !important;
        border: 1px solid #854D0E !important;
        font-weight: 800 !important;
        min-height: 2.8rem !important;
    }
    .st-key-open_water button {
        background: #A16207 !important;
        color: #FFF8DC !important;
        border: 1px solid #A16207 !important;
        font-weight: 800 !important;
        min-height: 2.8rem !important;
    }
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: #0F766E !important;
        color: #FFFFFF !important;
        border: 1px solid #0F766E !important;
        font-weight: 800 !important;
        font-size: 1.05rem !important;
        min-height: 3rem !important;
        border-radius: 12px !important;
        box-shadow: 0 6px 14px rgba(15, 118, 110, 0.28) !important;
    }
    button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background: #0B5F59 !important;
        border-color: #0B5F59 !important;
        color: #FFFFFF !important;
    }
    @media (max-width: 768px) {
        .block-container { padding-top: 4.5rem !important; padding-left: 0.8rem; padding-right: 0.8rem; }
        .trained-banner { padding: 0.9rem 0.95rem; }
        .hero { padding: 1.1rem 1rem; border-radius: 12px; }
        .project-card { min-height: auto; }
        .project-badge { flex-basis: 2.7rem; width: 2.7rem; height: 2.7rem; }
        .st-key-choice_isoko,
        .st-key-choice_water { padding: 0.95rem 0.9rem 1rem 0.9rem !important; }
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
        .st-key-panel_model,
        .st-key-panel_record,
        .st-key-panel_csv { padding: 0.7rem 0.75rem 0.95rem 0.75rem !important; }
    }
</style>
"""


def apply_page_style() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def hero(title: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


def project_card(kind: str, kicker: str, title: str, meta: str) -> None:
    st.markdown(
        f"""
        <div class="project-card project-card-{kind}">
            <div class="project-card-head">
                <div class="project-badge">{kind.zfill(2)}</div>
                <div>
                    <div class="project-kicker">{kicker}</div>
                    <h2>{title}</h2>
                    <p class="project-meta">{meta}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def test_section(kind: str, number: str, title: str, comment: str) -> None:
    st.markdown(
        f"""
        <div class="test-head test-{kind}">
            <div class="test-kicker">{number}</div>
            <h3>{title}</h3>
            <p>{comment}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def test_panel(kind: str):
    return st.container(border=True, key=f"panel_{kind}")


def trained_banner() -> None:
    st.markdown(
        """
        <div class="trained-banner">
            <div class="trained-kicker">This deployed model</div>
            <div class="trained-title">Trained</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def result_box(cluster: int | str, segment: str) -> None:
    st.markdown(
        f'<div class="result-box">Result: Cluster {cluster} · {segment}</div>',
        unsafe_allow_html=True,
    )
