"""Water service area preprocessing, matching CAT Q2.ipynb."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.constants import WATER_FEATURES

WATER_RANGE_CHECKS = {
    "distance_to_water_km": (0, None),
    "households_per_water_point": (0, None),
    "supply_hours_per_day": (0, 24),
    "pct_households_connected": (0, 100),
    "avg_use_m3_per_hh_month": (0, None),
    "non_revenue_water_pct": (0, 100),
}


def coerce_water_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in WATER_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def clean_water_training(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce CAT Q2.ipynb cleaning: median impute supply hours and non-revenue water."""
    notes: dict[str, Any] = {
        "original_rows": int(len(raw)),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_before": raw[WATER_FEATURES].isna().sum().to_dict()
        if set(WATER_FEATURES).issubset(raw.columns)
        else {},
    }
    df = coerce_water_numeric(raw)
    medians = {
        col: float(df[col].median())
        for col in ["supply_hours_per_day", "non_revenue_water_pct"]
    }
    for col, median in medians.items():
        df[col] = df[col].fillna(median)
    notes["medians"] = medians
    notes["rows_after_cleaning"] = int(len(df))
    return df.reset_index(drop=True), notes


def apply_water_training_rules(df: pd.DataFrame, artefacts: dict[str, Any]) -> pd.DataFrame:
    out = coerce_water_numeric(df)
    medians = artefacts["medians"]
    for col, median in medians.items():
        if col in out.columns:
            out[col] = out[col].fillna(median)
    return out


def validate_water_ranges(df: pd.DataFrame) -> dict[str, int]:
    invalid_counts: dict[str, int] = {}
    for col, (lower, upper) in WATER_RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        invalid = series < lower
        if upper is not None:
            invalid = invalid | (series > upper)
        invalid_counts[col] = int(invalid.fillna(False).sum())
    return invalid_counts


def validate_new_water_records(
    df: pd.DataFrame,
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing_cols = [c for c in WATER_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append("Missing required columns: " + ", ".join(missing_cols))
        return df, errors

    work = coerce_water_numeric(df)
    if work.empty:
        errors.append("The uploaded file contains no rows.")
        return work, errors

    if not allow_imputation:
        range_issues = validate_water_ranges(work)
        bad_range_cols = [c for c, n in range_issues.items() if n]
        if bad_range_cols:
            details = ", ".join(f"{c} ({range_issues[c]} invalid)" for c in bad_range_cols)
            errors.append("Out-of-range values found: " + details)
        missing_mask = work[WATER_FEATURES].isna().any(axis=1)
        if missing_mask.any():
            errors.append("Complete every required field before testing the record.")
    else:
        all_missing = work[WATER_FEATURES].isna().all(axis=1)
        if all_missing.any():
            errors.append(f"{int(all_missing.sum())} record(s) have no clustering features.")
    return work, errors


def fit_water_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[WATER_FEATURES])
    return scaler


def scale_water_features(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df[WATER_FEATURES])
