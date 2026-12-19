"""Load saved pipelines and assign clusters to new records."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from utils.constants import (
    ISOKO_CLUSTER_ACTIONS,
    ISOKO_CLUSTER_NAMES,
    ISOKO_CLUSTER_TRAITS,
    WATER_CLUSTER_ACTIONS,
    WATER_CLUSTER_NAMES,
    WATER_CLUSTER_TRAITS,
)
from utils.isoko_processing import (
    apply_isoko_training_rules,
    scale_isoko_features,
    validate_new_isoko_records,
)
from utils.paths import MODELS_DIR
from utils.water_processing import (
    apply_water_training_rules,
    scale_water_features,
    validate_new_water_records,
)


def load_isoko_pipeline() -> dict[str, Any]:
    path = MODELS_DIR / "isoko_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Isoko model is missing. Run python scripts/train_models.py first.")
    return joblib.load(path)


def load_water_pipeline() -> dict[str, Any]:
    path = MODELS_DIR / "water_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Water model is missing. Run python scripts/train_models.py first.")
    return joblib.load(path)


def _attach_cluster_text(
    prepared: pd.DataFrame,
    labels: np.ndarray,
    coords: np.ndarray,
    distances: np.ndarray,
    names: dict[int, str],
    traits: dict[int, str],
    actions: dict[int, str],
    cluster_col: str,
) -> pd.DataFrame:
    out = prepared.copy()
    out[cluster_col] = labels
    out["Segment"] = [names[int(c)] for c in labels]
    out["Characteristics"] = [traits[int(c)] for c in labels]
    out["Recommended_Action"] = [actions[int(c)] for c in labels]
    out["PC1"] = coords[:, 0]
    out["PC2"] = coords[:, 1]
    out["Distance_to_Center"] = distances
    return out


def _center_distances(scaled: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.array(
        [float(np.linalg.norm(scaled[i] - centers[int(labels[i])])) for i in range(len(labels))],
        dtype=float,
    )


def predict_isoko(
    df: pd.DataFrame,
    pipeline: dict[str, Any],
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame | None, list[str]]:
    work = df.copy()
    if allow_imputation:
        work = work.drop_duplicates().reset_index(drop=True)
    validated, errors = validate_new_isoko_records(work, allow_imputation=allow_imputation)
    if errors:
        return None, errors
    prepared = apply_isoko_training_rules(validated, pipeline["preprocessing"])
    scaled = scale_isoko_features(prepared, pipeline["scaler"])
    labels = pipeline["kmeans"].predict(scaled)
    coords = pipeline["pca_2d"].transform(scaled)
    distances = _center_distances(scaled, pipeline["kmeans"].cluster_centers_, labels)
    return (
        _attach_cluster_text(
            prepared,
            labels,
            coords,
            distances,
            ISOKO_CLUSTER_NAMES,
            ISOKO_CLUSTER_TRAITS,
            ISOKO_CLUSTER_ACTIONS,
            "Cluster",
        ),
        [],
    )


def predict_water(
    df: pd.DataFrame,
    pipeline: dict[str, Any],
    *,
    allow_imputation: bool,
) -> tuple[pd.DataFrame | None, list[str]]:
    validated, errors = validate_new_water_records(df, allow_imputation=allow_imputation)
    if errors:
        return None, errors
    prepared = apply_water_training_rules(validated, pipeline["preprocessing"])
    scaled = scale_water_features(prepared, pipeline["scaler"])
    labels = pipeline["kmeans"].predict(scaled)
    coords = pipeline["pca_2d"].transform(scaled)
    distances = _center_distances(scaled, pipeline["kmeans"].cluster_centers_, labels)
    return (
        _attach_cluster_text(
            prepared,
            labels,
            coords,
            distances,
            WATER_CLUSTER_NAMES,
            WATER_CLUSTER_TRAITS,
            WATER_CLUSTER_ACTIONS,
            "Cluster",
        ),
        [],
    )


def profile_comparison(record: pd.Series, profile: pd.DataFrame, cluster: int, features: list[str]) -> pd.DataFrame:
    rows = []
    cluster_row = profile.loc[cluster] if cluster in profile.index else profile.loc[str(cluster)]
    for feature in features:
        value = float(record[feature])
        mean = float(cluster_row[feature])
        rows.append(
            {
                "Feature": feature,
                "This record": round(value, 2),
                "Cluster average": round(mean, 2),
                "Difference": round(value - mean, 2),
            }
        )
    return pd.DataFrame(rows)
