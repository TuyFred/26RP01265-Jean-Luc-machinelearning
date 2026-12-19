"""Model-testing views for both unsupervised projects."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.constants import (
    DISTRICT_OPTIONS,
    GENDER_OPTIONS,
    ISOKO_CLUSTER_NAMES,
    ISOKO_FEATURES,
    ISOKO_REPORT,
    WATER_CLUSTER_NAMES,
    WATER_FEATURES,
    WATER_REPORT,
)
from utils.loaders import (
    get_isoko_labeled,
    get_isoko_pipeline,
    get_isoko_raw,
    get_water_labeled,
    get_water_pipeline,
    get_water_raw,
)
from utils.prediction import predict_isoko, predict_water, profile_comparison
from utils.ui import result_box, test_panel, test_section, trained_banner


@st.cache_data(show_spinner=False)
def verify_isoko_training() -> dict[str, Any]:
    pipeline = get_isoko_pipeline()
    raw = get_isoko_raw()
    labeled = get_isoko_labeled()
    result, errors = predict_isoko(raw, pipeline, allow_imputation=True)
    if errors or result is None:
        return {"ok": False, "errors": errors}
    merged = result.merge(labeled[["CustomerID", "Cluster"]], on="CustomerID", suffixes=("_pred", "_true"))
    matched = int((merged["Cluster_pred"] == merged["Cluster_true"]).sum())
    return {"ok": matched == len(merged) and len(merged) == ISOKO_REPORT["unique_customers"], "errors": []}


@st.cache_data(show_spinner=False)
def verify_water_training() -> dict[str, Any]:
    pipeline = get_water_pipeline()
    raw = get_water_raw()
    labeled = get_water_labeled()
    result, errors = predict_water(raw, pipeline, allow_imputation=True)
    if errors or result is None:
        return {"ok": False, "errors": errors}
    merged = result.merge(
        labeled[["service_area_id", "Cluster"]],
        on="service_area_id",
        suffixes=("_pred", "_true"),
    )
    matched = int((merged["Cluster_pred"] == merged["Cluster_true"]).sum())
    return {"ok": matched == len(merged) and len(merged) == WATER_REPORT["original_rows"], "errors": []}


def render_isoko_tester() -> None:
    pipeline = get_isoko_pipeline()
    labeled = get_isoko_labeled()
    raw = get_isoko_raw()
    check = verify_isoko_training()
    trained_banner()

    with test_panel("model"):
        test_section("model", "Test 1", "This deployed model", "Trained")
        c1, c2, c3 = st.columns(3)
        c1.metric("This deployed model", "Trained" if check["ok"] else "Check failed")
        c2.metric("K-Means", f"k = {ISOKO_REPORT['n_clusters']}")
        c3.metric("Silhouette", f"{ISOKO_REPORT['silhouette']:.3f}")
        if not check["ok"]:
            st.error("Model check failed.")
        profile = labeled.groupby("Cluster")[ISOKO_FEATURES].mean().round(1)
        profile["Size"] = labeled["Cluster"].value_counts().sort_index()
        st.dataframe(profile, width="stretch")

    with test_panel("record"):
        test_section("record", "Test 2", "One record", "Change a record and click Test this record.")
        options = labeled["CustomerID"].astype(str).tolist()
        default_index = options.index("C239") if "C239" in options else 0
        selected = st.selectbox("Customer", options, index=default_index, key="isoko_selected_id")
        row = labeled.loc[labeled["CustomerID"].astype(str) == selected].iloc[0]
        original_cluster = int(row["Cluster"])
        st.caption(f"Notebook: Cluster {original_cluster} · {ISOKO_CLUSTER_NAMES[original_cluster]}")

        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox(
            "Gender",
            GENDER_OPTIONS,
            index=GENDER_OPTIONS.index(row["Gender"]) if row["Gender"] in GENDER_OPTIONS else 0,
            key=f"isoko_gender_{selected}",
        )
        district = c2.selectbox(
            "District",
            DISTRICT_OPTIONS,
            index=DISTRICT_OPTIONS.index(row["District"]) if row["District"] in DISTRICT_OPTIONS else 0,
            key=f"isoko_district_{selected}",
        )
        c3.text_input("CustomerID", value=selected, disabled=True)
        age = c1.number_input("Age", min_value=1.0, max_value=120.0, value=float(row["Age"]), step=1.0, key=f"isoko_age_{selected}")
        income = c2.number_input("MonthlyIncome_RWF", min_value=0.0, value=float(row["MonthlyIncome_RWF"]), step=1000.0, key=f"isoko_income_{selected}")
        visits = c3.number_input("VisitsPerMonth", min_value=0.0, value=float(row["VisitsPerMonth"]), step=1.0, key=f"isoko_visits_{selected}")
        basket = c1.number_input("AvgBasket_RWF", min_value=0.0, value=float(row["AvgBasket_RWF"]), step=100.0, key=f"isoko_basket_{selected}")
        momo = c2.number_input("MoMoPayment_Percent", min_value=0.0, max_value=100.0, value=float(row["MoMoPayment_Percent"]), step=1.0, key=f"isoko_momo_{selected}")
        distance = c3.number_input("Distance_km", min_value=0.0, value=float(row["Distance_km"]), step=0.1, key=f"isoko_distance_{selected}")
        membership = c1.number_input("Membership_Months", min_value=0.0, value=float(row["Membership_Months"]), step=1.0, key=f"isoko_membership_{selected}")
        submitted = st.button("Test this record", type="primary", width="stretch", key=f"isoko_test_{selected}")

        reset = st.button("Reset record", key=f"isoko_reset_{selected}", width="stretch")
        current_record = pd.DataFrame(
            [
                {
                    "CustomerID": selected,
                    "Gender": gender,
                    "District": district,
                    "Age": age,
                    "MonthlyIncome_RWF": income,
                    "VisitsPerMonth": visits,
                    "AvgBasket_RWF": basket,
                    "MoMoPayment_Percent": momo,
                    "Distance_km": distance,
                    "Membership_Months": membership,
                }
            ]
        )
        if reset:
            st.session_state.pop("isoko_tested_id", None)
            st.session_state.pop("isoko_tested_record", None)
            st.rerun()
        if submitted:
            st.session_state["isoko_tested_id"] = selected
            st.session_state["isoko_tested_record"] = current_record

        if st.session_state.get("isoko_tested_id") == selected and "isoko_tested_record" in st.session_state:
            record = st.session_state["isoko_tested_record"]
        else:
            record = row.to_frame().T

        result, errors = predict_isoko(record, pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            pred = result.iloc[0]
            pred_cluster = int(pred["Cluster"])
            pred_name = str(pred["Segment"])
            result_box(pred_cluster, pred_name)
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted cluster", pred_cluster)
            r2.metric("Segment", pred_name)
            r3.metric("Distance to centre", f"{float(pred['Distance_to_Center']):.2f}")
            comparison = profile_comparison(pred, profile, pred_cluster, ISOKO_FEATURES)
            st.dataframe(comparison, width="stretch", hide_index=True)

    with test_panel("csv"):
        test_section("csv", "Test 3", "CSV upload", "Upload a CSV to test many records.")
        st.download_button(
            "Sample CSV",
            raw.head(8).to_csv(index=False).encode("utf-8"),
            file_name="isoko_sample.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="isoko_upload")
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"CSV error: {exc}")
            else:
                bulk, bulk_errors = predict_isoko(incoming, pipeline, allow_imputation=True)
                if bulk_errors:
                    for err in bulk_errors:
                        st.error(err)
                else:
                    show_cols = [c for c in ["CustomerID", "Cluster", "Segment", *ISOKO_FEATURES] if c in bulk.columns]
                    st.dataframe(bulk[show_cols], width="stretch", hide_index=True)
                    st.download_button(
                        "Download results",
                        bulk.to_csv(index=False).encode("utf-8"),
                        file_name="isoko_segmentation_results.csv",
                        mime="text/csv",
                    )


def render_water_tester() -> None:
    pipeline = get_water_pipeline()
    labeled = get_water_labeled()
    raw = get_water_raw()
    check = verify_water_training()
    trained_banner()

    with test_panel("model"):
        test_section("model", "Test 1", "This deployed model", "Trained")
        c1, c2, c3 = st.columns(3)
        c1.metric("This deployed model", "Trained" if check["ok"] else "Check failed")
        c2.metric("K-Means", f"k = {WATER_REPORT['n_clusters']}")
        c3.metric("Silhouette", f"{WATER_REPORT['silhouette']:.3f}")
        if not check["ok"]:
            st.error("Model check failed.")
        profile = labeled.groupby("Cluster")[WATER_FEATURES].mean().round(1)
        profile["Size"] = labeled["Cluster"].value_counts().sort_index()
        st.dataframe(profile, width="stretch")

    with test_panel("record"):
        test_section("record", "Test 2", "One record", "Change a record and click Test this record.")
        options = labeled["service_area_id"].astype(str).tolist()
        default_index = options.index("SA017") if "SA017" in options else 0
        selected = st.selectbox("Service area", options, index=default_index, key="water_selected_id")
        row = labeled.loc[labeled["service_area_id"].astype(str) == selected].iloc[0]
        original_cluster = int(row["Cluster"])
        st.caption(f"Notebook: Cluster {original_cluster} · {WATER_CLUSTER_NAMES[original_cluster]}")

        c1, c2, c3 = st.columns(3)
        c1.text_input("service_area_id", value=selected, disabled=True)
        distance = c2.number_input("distance_to_water_km", min_value=0.0, value=float(row["distance_to_water_km"]), step=0.01, key=f"water_distance_{selected}")
        households = c3.number_input(
            "households_per_water_point",
            min_value=0.0,
            value=float(row["households_per_water_point"]),
            step=1.0,
            key=f"water_households_{selected}",
        )
        hours = c1.number_input("supply_hours_per_day", min_value=0.0, max_value=24.0, value=float(row["supply_hours_per_day"]), step=0.1, key=f"water_hours_{selected}")
        connected = c2.number_input(
            "pct_households_connected",
            min_value=0.0,
            max_value=100.0,
            value=float(row["pct_households_connected"]),
            step=0.1,
            key=f"water_connected_{selected}",
        )
        use = c3.number_input("avg_use_m3_per_hh_month", min_value=0.0, value=float(row["avg_use_m3_per_hh_month"]), step=0.1, key=f"water_use_{selected}")
        nrw = c1.number_input("non_revenue_water_pct", min_value=0.0, max_value=100.0, value=float(row["non_revenue_water_pct"]), step=0.1, key=f"water_nrw_{selected}")
        submitted = st.button("Test this record", type="primary", width="stretch", key=f"water_test_{selected}")

        reset = st.button("Reset record", key=f"water_reset_{selected}", width="stretch")
        current_record = pd.DataFrame(
            [
                {
                    "service_area_id": selected,
                    "distance_to_water_km": distance,
                    "households_per_water_point": households,
                    "supply_hours_per_day": hours,
                    "pct_households_connected": connected,
                    "avg_use_m3_per_hh_month": use,
                    "non_revenue_water_pct": nrw,
                }
            ]
        )
        if reset:
            st.session_state.pop("water_tested_id", None)
            st.session_state.pop("water_tested_record", None)
            st.rerun()
        if submitted:
            st.session_state["water_tested_id"] = selected
            st.session_state["water_tested_record"] = current_record

        if st.session_state.get("water_tested_id") == selected and "water_tested_record" in st.session_state:
            record = st.session_state["water_tested_record"]
        else:
            record = row.to_frame().T

        result, errors = predict_water(record, pipeline, allow_imputation=False)
        if errors:
            for err in errors:
                st.error(err)
        else:
            pred = result.iloc[0]
            pred_cluster = int(pred["Cluster"])
            pred_name = str(pred["Segment"])
            result_box(pred_cluster, pred_name)
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted cluster", pred_cluster)
            r2.metric("Group", pred_name)
            r3.metric("Distance to centre", f"{float(pred['Distance_to_Center']):.2f}")
            comparison = profile_comparison(pred, profile, pred_cluster, WATER_FEATURES)
            st.dataframe(comparison, width="stretch", hide_index=True)

    with test_panel("csv"):
        test_section("csv", "Test 3", "CSV upload", "Upload a CSV to test many records.")
        st.download_button(
            "Sample CSV",
            raw.head(8).to_csv(index=False).encode("utf-8"),
            file_name="water_sample.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="water_upload")
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"CSV error: {exc}")
            else:
                bulk, bulk_errors = predict_water(incoming, pipeline, allow_imputation=True)
                if bulk_errors:
                    for err in bulk_errors:
                        st.error(err)
                else:
                    show_cols = [c for c in ["service_area_id", "Cluster", "Segment", *WATER_FEATURES] if c in bulk.columns]
                    st.dataframe(bulk[show_cols], width="stretch", hide_index=True)
                    st.download_button(
                        "Download results",
                        bulk.to_csv(index=False).encode("utf-8"),
                        file_name="water_clustering_results.csv",
                        mime="text/csv",
                    )
