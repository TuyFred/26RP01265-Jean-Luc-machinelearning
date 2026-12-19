"""Reproduce the notebook pipelines and save deployment artefacts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import joblib
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.constants import ISOKO_FEATURES, WATER_FEATURES
from utils.isoko_processing import clean_isoko_training, fit_isoko_scaler, scale_isoko_features
from utils.paths import DATA_DIR, MODELS_DIR
from utils.water_processing import clean_water_training, fit_water_scaler, scale_water_features


def train_isoko() -> dict:
    raw = pd.read_csv(DATA_DIR / "isoko_customers.csv")
    df, notes = clean_isoko_training(raw)
    scaler = fit_isoko_scaler(df)
    X = scale_isoko_features(df, scaler)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    hierarchical = AgglomerativeClustering(n_clusters=4, linkage="ward")
    hier_labels = hierarchical.fit_predict(X)
    pca = PCA()
    pca.fit(X)
    pca_2d = PCA(n_components=2)
    coords = pca_2d.fit_transform(X)

    df = df.copy()
    df["Cluster"] = labels
    df["HC_Cluster"] = hier_labels
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]

    expected_sizes = {0: 63, 1: 87, 2: 60, 3: 90}
    sizes = pd.Series(labels).value_counts().sort_index().astype(int).to_dict()
    metrics = {
        "n_customers": int(len(df)),
        "cluster_sizes": sizes,
        "silhouette": float(silhouette_score(X, labels)),
        "hierarchical_ari": float(adjusted_rand_score(labels, hier_labels)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_two_components": float(pca.explained_variance_ratio_[:2].sum()),
        "label_match_with_notebook": sizes == expected_sizes,
        "notes": notes,
    }
    artefact = {
        "project": "isoko",
        "features": ISOKO_FEATURES,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "pca_2d": pca_2d,
        "preprocessing": {"medians": notes["medians"]},
        "metrics": metrics,
        "source": "CAT.ipynb",
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefact, MODELS_DIR / "isoko_pipeline.joblib")
    df.to_csv(DATA_DIR / "isoko_labeled.csv", index=False)
    return metrics


def train_water() -> dict:
    raw = pd.read_csv(DATA_DIR / "water_service_areas_simulated.csv")
    df, notes = clean_water_training(raw)
    scaler = fit_water_scaler(df)
    X = scale_water_features(df, scaler)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    pca = PCA()
    pca.fit(X)
    pca_2d = PCA(n_components=2)
    coords = pca_2d.fit_transform(X)

    df = df.copy()
    df["Cluster"] = labels
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]

    expected_sizes = {0: 56, 1: 45, 2: 84}
    sizes = pd.Series(labels).value_counts().sort_index().astype(int).to_dict()
    metrics = {
        "n_records": int(len(df)),
        "cluster_sizes": sizes,
        "silhouette": float(silhouette_score(X, labels)),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_two_components": float(pca.explained_variance_ratio_[:2].sum()),
        "label_match_with_notebook": sizes == expected_sizes,
        "notes": notes,
    }
    artefact = {
        "project": "water",
        "features": WATER_FEATURES,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "pca_2d": pca_2d,
        "preprocessing": {"medians": notes["medians"]},
        "metrics": metrics,
        "source": "CAT Q2.ipynb",
    }
    joblib.dump(artefact, MODELS_DIR / "water_pipeline.joblib")
    df.to_csv(DATA_DIR / "water_labeled.csv", index=False)
    return metrics


def main() -> None:
    isoko = train_isoko()
    water = train_water()
    summary = {"isoko": isoko, "water": water}
    (MODELS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    if not isoko.get("label_match_with_notebook"):
        raise SystemExit("Isoko labels do not match CAT.ipynb.")
    if not water.get("label_match_with_notebook"):
        raise SystemExit("Water labels do not match CAT Q2.ipynb.")
    print("Training complete. Labels match the original notebooks.")


if __name__ == "__main__":
    main()
