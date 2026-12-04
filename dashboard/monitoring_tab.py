"""Monitoring tab: the history of tuning runs, and a data-drift check against the training data."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.campaign_tab import test_customer_ids  # noqa: E402
from dashboard.whatif_tab import get_model  # noqa: E402
from src.drift import (MODERATE, STABLE, drift_summary, feature_drift_table,  # noqa: E402
                       prediction_drift, sample_warning)
from src.experiment_log import experiments_table, load_experiments  # noqa: E402
from src.model_comparison import load_oof  # noqa: E402
from src.model_training import load_split  # noqa: E402
from src.prediction import prepare_features, score_customers  # noqa: E402
from src.upload_validation import UploadError, read_upload, validate_and_convert  # noqa: E402

SOURCES = ["Customers selected in the sidebar", "Held-out test set", "Upload a CSV"]
STATUS_COLORS = {"Stable": "#55a868", "Moderate": "#dd8452", "Major": "#c44e52"}


@st.cache_data(show_spinner=False)
def reference_features() -> pd.DataFrame:
    """The features of the customers the model was trained on."""
    return load_split()[0]


@st.cache_data(show_spinner=False)
def reference_probabilities(model_name: str):
    """Out-of-fold probabilities for the training customers (each scored by a model that never saw them)."""
    oof = load_oof()
    return None if oof is None or model_name not in oof.columns else oof[model_name].to_numpy()


def _show(fig, key: str) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def _style(fig, title: str, height: int = 380):
    fig.update_layout(template="plotly_white", title=title, height=height,
                      margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return fig


def _experiments() -> None:
    st.subheader("Experiment history")
    records = load_experiments()
    if not records:
        st.info("No tuning runs are logged yet. Run `python -m src.experiment_log --backfill` to "
                "add the last run, or `python -m src.model_tuning` to create a new one.")
        return
    table = experiments_table(records)
    st.dataframe(table, hide_index=True)
    st.caption("One row per tuning run. Records marked backfilled were rebuilt from the saved "
               "artifacts, so their code version and package versions are unknown.")

    latest = records[-1]
    when = latest["timestamp_utc"].replace("T", " ")[:16]
    with st.expander(f"Models and settings in the latest run ({when} UTC)"):
        models = pd.DataFrame(latest["models"]).drop(columns=["best_params"])
        st.dataframe(models, hide_index=True)
        st.write(f"Random seed {latest['random_seed']}, {latest['training_rows']:,} training "
                 f"customers, selection tolerance {latest['selection_tolerance']:.0%}.")
        for model in latest["models"]:
            if model.get("best_params"):
                st.markdown(f"**{model['name']}** best settings")
                st.json(model["best_params"], expanded=False)
    if len(records) >= 2:
        fig = px.line(table, x="run time (UTC)", y="net benefit ($)", markers=True,
                      color="chosen model", labels={"net benefit ($)": "Chosen model's net benefit ($)"})
        _show(_style(fig, "Net benefit of the chosen model, run by run", 320), "experiment_trend")


def _new_data(source: str, data, filtered, X_all, test_ids):
    """Return (features of the new data, model probabilities for it) or None."""
    if source == SOURCES[0]:
        return X_all.loc[filtered.index], filtered["churn_probability"].to_numpy()
    if source == SOURCES[1]:
        index = data.index[data["customer_id"].isin(test_ids)]
        return X_all.loc[index], data.loc[index, "churn_probability"].to_numpy()
    uploaded = st.file_uploader("Upload a CSV in the Telco format (see the Upload & Score tab)",
                                type=["csv"], key="drift_upload")
    if uploaded is None:
        st.info("Upload a CSV to compare it with the training data.")
        return None
    try:
        clean = validate_and_convert(read_upload(uploaded))
    except UploadError as error:
        st.error("This file cannot be used:")
        st.code(str(error), language=None)
        return None
    model, metadata = get_model()
    return prepare_features(clean), score_customers(clean, model, metadata)["churn_probability"].to_numpy()


def _drift(data, filtered, X_all, metadata) -> None:
    st.subheader("Data drift check")
    st.caption("Does new data look like the data the model was trained on? PSI (population "
               "stability index) compares each feature's distribution. A drift flag means the model "
               "is being used on customers unlike its training data. It does not mean the model is "
               "wrong; check its performance once outcomes are known.")
    source = st.radio("Compare the training data with", SOURCES, horizontal=True, key="drift_source")
    chosen = _new_data(source, data, filtered, X_all, test_customer_ids())
    if chosen is None:
        return
    new_features, new_proba = chosen
    reference = reference_features()
    table = feature_drift_table(reference, new_features)
    summary = drift_summary(table)

    warning = sample_warning(len(new_features))
    if warning:
        st.warning(warning)
    if source == SOURCES[0]:
        st.caption("A filtered group differs from the training data by construction, so this shows "
                   "how the check reacts. Clear the sidebar filters to see an unchanged picture.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers compared", f"{len(new_features):,}")
    k2.metric("Stable features", summary["Stable"])
    k3.metric("Moderate drift", summary["Moderate"])
    k4.metric("Major drift", summary["Major"])

    fig = px.bar(table.sort_values("psi"), x="psi", y="feature", orientation="h", color="status",
                 color_discrete_map=STATUS_COLORS, labels={"psi": "PSI", "feature": ""})
    fig.add_vline(x=STABLE, line_dash="dash", line_color="#9ca3af")
    fig.add_vline(x=MODERATE, line_dash="dash", line_color="#9ca3af")
    _show(_style(fig, "Drift by feature (dashed lines at 0.10 and 0.25)", 120 + 26 * len(table)),
          "drift_psi")
    st.dataframe(table.rename(columns={"psi": "PSI"}).assign(PSI=lambda t: t["PSI"].round(3)),
                 hide_index=True)

    feature = st.selectbox("Look at one feature", table["feature"].tolist(), key="drift_feature")
    if feature in ("tenure_months", "monthly_charges"):
        frame = pd.concat([reference[[feature]].assign(dataset="Training data"),
                           new_features[[feature]].assign(dataset="New data")])
        fig = px.histogram(frame, x=feature, color="dataset", barmode="overlay", opacity=0.6,
                           histnorm="probability density", nbins=30)
    else:
        shares = pd.DataFrame({
            "Training data": reference[feature].value_counts(normalize=True),
            "New data": new_features[feature].value_counts(normalize=True)}).fillna(0)
        shares = shares.rename_axis(feature).reset_index().melt(id_vars=feature, var_name="dataset",
                                                                 value_name="share")
        shares[feature] = shares[feature].astype(str)
        fig = px.bar(shares, x=feature, y="share", color="dataset", barmode="group")
    _show(_style(fig, f"{feature}: training data vs new data", 340), "drift_feature_chart")

    reference_proba = reference_probabilities(metadata["model_name"])
    if reference_proba is not None:
        st.subheader("Has the model's output shifted?")
        tiers = metadata["risk_thresholds"]
        result = prediction_drift(reference_proba, new_proba, tiers["medium"], tiers["high"])
        p1, p2, p3 = st.columns(3)
        p1.metric("Average churn probability", f"{result['new_mean']:.1%}",
                  delta=f"{100 * (result['new_mean'] - result['reference_mean']):+.1f} points vs training")
        p2.metric("Flagged for retention", f"{result['new_flagged_share']:.1%}",
                  delta=f"{100 * (result['new_flagged_share'] - result['reference_flagged_share']):+.1f} points")
        p3.metric("High risk", f"{result['new_high_share']:.1%}",
                  delta=f"{100 * (result['new_high_share'] - result['reference_high_share']):+.1f} points")
        st.caption(f"PSI of the probabilities: {result['psi']:.3f}. The reference uses out-of-fold "
                   "probabilities for the training customers. Scores of customers the model trained "
                   "on are slightly optimistic, so small differences are expected.")


def render(data: pd.DataFrame, filtered: pd.DataFrame, X_all: pd.DataFrame, metadata: dict) -> None:
    st.markdown("### Monitoring")
    st.caption("Keep track of how the model was built over time, and check whether the data it "
               "is used on still looks like the data it learned from.")
    _experiments()
    st.divider()
    _drift(data, filtered, X_all, metadata)