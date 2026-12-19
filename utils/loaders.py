"""Cached loading of models and labelled datasets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.paths import DATA_DIR
from utils.prediction import load_isoko_pipeline, load_water_pipeline


@st.cache_resource(show_spinner=False)
def get_isoko_pipeline():
    return load_isoko_pipeline()


@st.cache_resource(show_spinner=False)
def get_water_pipeline():
    return load_water_pipeline()


@st.cache_data(show_spinner=False)
def get_isoko_labeled() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "isoko_labeled.csv")


@st.cache_data(show_spinner=False)
def get_water_labeled() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "water_labeled.csv")


@st.cache_data(show_spinner=False)
def get_isoko_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "isoko_customers.csv")


@st.cache_data(show_spinner=False)
def get_water_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "water_service_areas_simulated.csv")
