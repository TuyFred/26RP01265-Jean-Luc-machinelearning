"""Isoko customer segmentation preprocessing, matching CAT.ipynb."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.constants import ISOKO_FEATURES

ISOKO_RANGE_CHECKS = {
    "Age": (1, 120),
    "MonthlyIncome_RWF": (0, None),
    "VisitsPerMonth": (0, None),
    "AvgBasket_RWF": (0, None),
    "MoMoPayment_Percent": (0, 100),
    "Distance_km": (0, None),
    "Membership_Months": (0, None),
}


def coerce_isoko_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ISOKO_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def clean_isoko_training(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce CAT.ipynb cleaning: drop duplicate rows, impute missing values with the median."""
    notes: dict[str, Any] = {
        "original_rows": int(len(raw)),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_before": raw.isna().sum().to_dict(),
    }
    df = raw.drop_duplicates().copy()
    df = coerce_isoko_numeric(df)
    medians = {col: float(df[col].median()) for col in ["Age", "MonthlyIncome_RWF", "Distance_km"]}
    for col, median in medians.items():
        df[col] = df[col].fillna(median)
    notes["rows_after_cleaning"] = int(len(df))
    notes["medians"] = medians
    return df.reset_index(drop=True), notes


def apply_isoko_training_rules(df: pd.DataFrame, artefacts: dict[str, Any]) -> pd.DataFrame:
    out = coerce_isoko_numeric(df)
    medians = artefacts["medians"]
    for col, median in medians.items():
        if col in out.columns:
            out[col] = out[col].fillna(median)
    return out


def validate_isoko_ranges(df: pd.DataFrame) -> dict[str, int]:
    invalid_counts: dict[str, int] = {}
    for col, (lower, upper) in ISOKO_RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        invalid = series < lower
        if upper is not None:
            invalid = invalid | (series > upper)
        invalid_counts[col] = int(invalid.fillna(False).sum())
    return invalid_counts


def validate_new_isoko_records(
    df: pd.DataFrame,
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing_cols = [c for c in ISOKO_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append("Missing required columns: " + ", ".join(missing_cols))
        return df, errors

    work = coerce_isoko_numeric(df)
    if work.empty:
        errors.append("The uploaded file contains no rows.")
        return work, errors

    if not allow_imputation:
        range_issues = validate_isoko_ranges(work)
        bad_range_cols = [c for c, n in range_issues.items() if n]
        if bad_range_cols:
            details = ", ".join(f"{c} ({range_issues[c]} invalid)" for c in bad_range_cols)
            errors.append("Out-of-range values found: " + details)
        missing_mask = work[ISOKO_FEATURES].isna().any(axis=1)
        if missing_mask.any():
            errors.append("Complete every required field before testing the record.")
    else:
        all_missing = work[ISOKO_FEATURES].isna().all(axis=1)
        if all_missing.any():
            errors.append(f"{int(all_missing.sum())} record(s) have no clustering features.")
    return work, errors


def fit_isoko_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[ISOKO_FEATURES])
    return scaler


def scale_isoko_features(df: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(df[ISOKO_FEATURES])
