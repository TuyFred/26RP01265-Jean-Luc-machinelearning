"""Compare deployed predictions with the original notebook cluster labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.prediction import load_isoko_pipeline, load_water_pipeline, predict_isoko, predict_water


def test_isoko() -> None:
    pipeline = load_isoko_pipeline()
    raw = pd.read_csv(ROOT / "data" / "isoko_customers.csv")
    labeled = pd.read_csv(ROOT / "data" / "isoko_labeled.csv")
    result, errors = predict_isoko(raw, pipeline, allow_imputation=True)
    assert not errors, errors
    merged = result.merge(labeled[["CustomerID", "Cluster"]], on="CustomerID", suffixes=("_pred", "_true"))
    match = (merged["Cluster_pred"] == merged["Cluster_true"]).mean()
    print(f"Isoko original-file match: {match:.4f} on {len(merged)} customers")
    assert match == 1.0
    assert len(merged) == 300

    sample = labeled.iloc[0]
    one_result, one_errors = predict_isoko(sample.to_frame().T, pipeline, allow_imputation=False)
    assert not one_errors, one_errors
    assert int(one_result.iloc[0]["Cluster"]) == int(sample["Cluster"])
    print("Isoko single-record assignment matches notebook label:", sample["CustomerID"], int(sample["Cluster"]))


def test_water() -> None:
    pipeline = load_water_pipeline()
    raw = pd.read_csv(ROOT / "data" / "water_service_areas_simulated.csv")
    labeled = pd.read_csv(ROOT / "data" / "water_labeled.csv")
    result, errors = predict_water(raw, pipeline, allow_imputation=True)
    assert not errors, errors
    merged = result.merge(labeled[["service_area_id", "Cluster"]], on="service_area_id", suffixes=("_pred", "_true"))
    match = (merged["Cluster_pred"] == merged["Cluster_true"]).mean()
    print(f"Water original-file match: {match:.4f} on {len(merged)} records")
    assert match == 1.0
    assert len(merged) == 185

    sample = labeled.iloc[0]
    one_result, one_errors = predict_water(sample.to_frame().T, pipeline, allow_imputation=False)
    assert not one_errors, one_errors
    assert int(one_result.iloc[0]["Cluster"]) == int(sample["Cluster"])
    print("Water single-record assignment matches notebook label:", sample["service_area_id"], int(sample["Cluster"]))


if __name__ == "__main__":
    test_isoko()
    test_water()
    print("All pipeline tests passed.")
