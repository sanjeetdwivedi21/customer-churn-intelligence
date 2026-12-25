"""Model Comparison, Model Card and Monitoring (experiment history and data drift)."""
from functools import lru_cache
from typing import Literal

import pandas as pd
import plotly.express as px
import sklearn
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.dashboard_common import Filters, apply_filters, frame_to_table
from api.dashboard_data import ensure_database, load_data, model_features, test_customer_ids
from api.figstyle import raw_plotly_json
from src.config import MODELS_DIR, REPORTS_DIR
from src.drift import MODERATE, STABLE, drift_summary, feature_drift_table, prediction_drift, sample_warning
from src.experiment_log import experiments_table, load_experiments
from src.model_card import held_out_metrics
from src.model_comparison import (agreement_tables, annotate, calibration_table, choose_model, load_oof,
                                  metrics_table, net_benefit_table, pr_table, roc_table, selection_table)
from src.model_training import load_split

router = APIRouter()
COLORS = {"Logistic Regression": "#c44e52", "Random Forest": "#4c72b0",
          "Gradient Boosting": "#55a868", "XGBoost": "#dd8452"}
STATUS_COLORS = {"Stable": "#55a868", "Moderate": "#dd8452", "Major": "#c44e52"}


def _style(fig, title: str, height: int = 380):
    fig.update_layout(template="plotly_white", title=title, height=height,
                      margin={"l": 10, "r": 10, "t": 55, "b": 10}, legend_title_text="")
    return fig


def _plot(fig, title: str, height: int = 380) -> dict:
    return raw_plotly_json(_style(fig, title, height))


@lru_cache(maxsize=1)
def _oof():
    return load_oof()


# ---------------------------------------------------------------- Model Comparison
class ComparisonQuery(BaseModel):
    offer_cost: int | None = Field(None, ge=5, le=300)
    success_rate: int | None = Field(None, ge=5, le=80)       # percent
    horizon: int | None = Field(None, ge=3, le=36)


@router.post("/comparison")
def comparison(q: ComparisonQuery) -> dict:
    oof = _oof()
    if oof is None:
        return {"missing": True}
    _, meta = load_data()
    defaults, tolerance, saved = meta["assumptions"], meta["selection_tolerance"], meta["model_name"]
    offer = q.offer_cost if q.offer_cost is not None else int(defaults["offer_cost"])
    success = (q.success_rate if q.success_rate is not None else int(round(100 * defaults["offer_success_rate"]))) / 100
    horizon = q.horizon if q.horizon is not None else int(defaults["value_horizon_months"])
    assumptions = {"offer_cost": offer, "success_rate": success, "horizon_months": horizon}

    selection = annotate(selection_table(oof, **assumptions), tolerance)
    chosen = choose_model(selection, tolerance)
    if chosen is None:
        notice = {"kind": "warning", "text": "With these assumptions no model beats contacting nobody."}
    elif chosen == saved:
        notice = {"kind": "success", "text": f"Under these assumptions the selection rule picks **{chosen}**, the same "
                  "model that is saved and used everywhere in this app."}
    else:
        notice = {"kind": "info", "text": f"Under these assumptions the selection rule would pick **{chosen}**. The saved "
                  f"model is **{saved}**, chosen with the default assumptions. Changing the saved model means "
                  "re-running model_tuning."}

    metrics = metrics_table(oof)
    table = metrics.merge(selection, on="model").sort_values("net_benefit", ascending=False)
    display = pd.DataFrame({
        "model": table["model"], "ROC-AUC": table["roc_auc"].round(3), "PR-AUC": table["pr_auc"].round(3),
        "Brier": table["brier"].round(3), "best threshold": table["best_threshold"],
        "recall": table["recall"].round(3), "precision": table["precision"].round(3),
        "net benefit ($)": table["net_benefit"].round(0).astype(int),
        f"within {tolerance:.0%} of best": table["within_tolerance"].map({True: "Yes", False: "No"}),
        "complexity (1 = simplest)": table["complexity"]})
    spread = float(metrics["roc_auc"].max() - metrics["roc_auc"].min())

    roc = px.line(roc_table(oof), x="fpr", y="tpr", color="model", color_discrete_map=COLORS,
                  labels={"fpr": "False positive rate", "tpr": "True positive rate (recall)"})
    roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "#9ca3af"})
    pr = px.line(pr_table(oof), x="recall", y="precision", color="model", color_discrete_map=COLORS)
    pr.add_hline(y=float(oof["churn"].mean()), line_dash="dash", line_color="#9ca3af",
                 annotation_text="no skill", annotation_position="bottom right")
    cal = px.line(calibration_table(oof), x="mean_predicted", y="actual_rate", color="model", markers=True,
                  color_discrete_map=COLORS,
                  labels={"mean_predicted": "Average predicted probability", "actual_rate": "Actual churn rate"})
    cal.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "#9ca3af"})
    net = px.line(net_benefit_table(oof, **assumptions), x="threshold", y="net_benefit", color="model",
                  color_discrete_map=COLORS,
                  labels={"threshold": "Probability threshold", "net_benefit": "Estimated net benefit ($)"})
    net.add_hline(y=0, line_color="#9ca3af")
    spearman, overlap = agreement_tables(oof)
    spearman_fig = px.imshow(spearman, text_auto=".2f", zmin=0.5, zmax=1, color_continuous_scale="Blues", aspect="auto")
    overlap_fig = px.imshow(overlap, text_auto=".0%", zmin=0, zmax=1, color_continuous_scale="Blues", aspect="auto")
    return {
        "missing": False,
        "defaults": {"offer_cost": int(defaults["offer_cost"]), "success_rate": int(round(100 * defaults["offer_success_rate"])),
                     "horizon": int(defaults["value_horizon_months"])},
        "notice": notice, "table": frame_to_table(display),
        "spread_caption": (f"The four models are within {spread:.3f} ROC-AUC of each other. The rule: pick the simplest "
                           f"model whose net benefit is within {tolerance:.0%} of the best, because extra complexity is only "
                           "worth paying for if it earns more. Net benefit is assumption-based; each model is shown at its "
                           "own best threshold, found on these same training predictions."),
        "figures": {
            "roc": _plot(roc, "ROC curves (out-of-fold)"), "pr": _plot(pr, "Precision-recall curves (out-of-fold)"),
            "calibration": _plot(cal, "Calibration (closer to the dashed line is better)"),
            "net": _plot(net, "Net benefit by threshold (under the assumptions above)"),
            "spearman": _plot(spearman_fig, "Rank correlation of predicted risk", 340),
            "overlap": _plot(overlap_fig, "Overlap of the top 10% riskiest customers", 340)}}


# ---------------------------------------------------------------- Model Card
def _read_csv(path):
    return pd.read_csv(path) if path.exists() else None


@router.get("/model-card")
def model_card() -> dict:
    data, meta = load_data()
    pool = data[data["customer_id"].isin(test_customer_ids())]
    m = held_out_metrics(pool["churn"], pool["churn_probability"], meta["threshold"])
    a, tiers = meta["assumptions"], meta["risk_thresholds"]
    comparison = _read_csv(MODELS_DIR / "tuning_summary.csv")
    drivers = _read_csv(REPORTS_DIR / "shap_global_importance.csv")
    return {
        "model_name": meta["model_name"], "trained_rows": f"{meta['trained_on_rows']:,}",
        "threshold": f"{meta['threshold']:.2f}", "features": len(meta["feature_columns"]),
        "trained_caption": (f"Trained {meta['trained_at_utc'][:10]} | random seed {meta['random_seed']} | "
                            f"scikit-learn {sklearn.__version__}"),
        "training_data": ("IBM Telco Customer Churn sample dataset: 7,043 customers, 26.5% churned. Split 80/20 with the "
                          f"same churn share in both parts (stratified, seed {meta['random_seed']}). The test part was used "
                          "once, after the model and threshold were fixed. It has no usage, complaint or price-change history."),
        "feature_columns": ", ".join(meta["feature_columns"]),
        "performance": [
            {"label": "ROC-AUC", "value": f"{m['roc_auc']:.3f}"}, {"label": "PR-AUC", "value": f"{m['pr_auc']:.3f}"},
            {"label": "Recall", "value": f"{m['recall']:.1%}", "help": "Share of churners flagged at the decision threshold"},
            {"label": "Precision", "value": f"{m['precision']:.1%}", "help": "Share of flagged customers who churned"},
            {"label": "Brier score", "value": f"{m['brier']:.3f}", "help": "Lower is better. Measures how accurate the probabilities are"},
            {"label": "Customers", "value": f"{m['customers']:,}"}],
        "performance_caption": (f"At threshold {meta['threshold']:.2f} the model flags {m['flagged']:,} customers. The threshold "
                                "is low on purpose: an offer costs far less than a lost customer is worth (under the business "
                                "assumptions below), so missing churners costs more than contacting a few loyal customers. "
                                "Metrics carry about +/- 0.02 of sampling noise."),
        "comparison": None if comparison is None else frame_to_table(
            comparison[["model", "cv_roc_auc", "oof_pr_auc", "threshold", "recall", "precision", "net_benefit"]]),
        "assumptions": (f"Offer cost ${a['offer_cost']:.0f}, offer success rate {a['offer_success_rate']:.0%}, a saved customer "
                        f"is worth {a['value_horizon_months']} months of their bill. Change them in the Campaign tab. Risk tiers: "
                        f"Medium from {tiers['medium']:.2f}, High from {tiers['high']:.2f}."),
        "drivers": None if drivers is None else frame_to_table(
            drivers.head(5).rename(columns={"mean_abs_shap": "mean |SHAP|", "share_pct": "share (%)"}))}


# ---------------------------------------------------------------- Monitoring: experiments
@router.get("/monitoring/experiments")
def experiments() -> dict:
    records = load_experiments()
    if not records:
        return {"empty": True}
    table = experiments_table(records)
    latest = records[-1]
    when = latest["timestamp_utc"].replace("T", " ")[:16]
    models = pd.DataFrame(latest["models"]).drop(columns=["best_params"])
    trend = None
    if len(records) >= 2:
        fig = px.line(table, x="run time (UTC)", y="net benefit ($)", markers=True, color="chosen model",
                      labels={"net benefit ($)": "Chosen model's net benefit ($)"})
        trend = _plot(fig, "Net benefit of the chosen model, run by run", 320)
    return {"empty": False, "table": frame_to_table(table), "latest_title": f"Models and settings in the latest run ({when} UTC)",
            "models": frame_to_table(models),
            "latest_text": (f"Random seed {latest['random_seed']}, {latest['training_rows']:,} training customers, "
                            f"selection tolerance {latest['selection_tolerance']:.0%}."),
            "params": [{"name": m["name"], "json": m["best_params"]} for m in latest["models"] if m.get("best_params")],
            "trend": trend}


# ---------------------------------------------------------------- Monitoring: drift
@lru_cache(maxsize=1)
def _reference_features() -> pd.DataFrame:
    ensure_database()
    return load_split()[0]


@lru_cache(maxsize=1)
def _reference_probabilities(model_name: str):
    oof = _oof()
    return None if oof is None or model_name not in oof.columns else oof[model_name].to_numpy()


class DriftQuery(BaseModel):
    source: Literal["sidebar", "test", "upload"] = "sidebar"
    filters: Filters = Filters()
    feature: str | None = None
    upload_id: str | None = None          # from POST /monitoring/upload, when source == "upload"


def _delta(value: float, text: str) -> dict:
    return {"text": text, "positive": value >= 0}


@router.post("/monitoring/drift")
def drift(q: DriftQuery) -> dict:
    data, meta = load_data()
    x_all = model_features()
    if q.source == "upload":
        if not q.upload_id:
            raise HTTPException(status_code=422, detail="upload_id is required for source 'upload'")
        from api.dashboard_upload import drift_uploads
        stored = drift_uploads.get(q.upload_id)
        new_features, new_proba = stored["features"], stored["proba"]
    else:
        if q.source == "sidebar":
            index = apply_filters(data, q.filters).index
        else:
            index = data.index[data["customer_id"].isin(test_customer_ids())]
        if len(index) == 0:
            return {"empty": True}
        new_features, new_proba = x_all.loc[index], data.loc[index, "churn_probability"].to_numpy()
    reference = _reference_features()
    table = drift_summary_table = feature_drift_table(reference, new_features)
    summary = drift_summary(table)

    fig = px.bar(table.sort_values("psi"), x="psi", y="feature", orientation="h", color="status",
                 color_discrete_map=STATUS_COLORS, labels={"psi": "PSI", "feature": ""})
    fig.add_vline(x=STABLE, line_dash="dash", line_color="#9ca3af")
    fig.add_vline(x=MODERATE, line_dash="dash", line_color="#9ca3af")
    features = table["feature"].tolist()
    feature = q.feature if q.feature in features else features[0]
    if feature in ("tenure_months", "monthly_charges"):
        frame = pd.concat([reference[[feature]].assign(dataset="Training data"),
                           new_features[[feature]].assign(dataset="New data")])
        ffig = px.histogram(frame, x=feature, color="dataset", barmode="overlay", opacity=0.6,
                            histnorm="probability density", nbins=30)
    else:
        shares = pd.DataFrame({"Training data": reference[feature].value_counts(normalize=True),
                               "New data": new_features[feature].value_counts(normalize=True)}).fillna(0)
        shares = shares.rename_axis(feature).reset_index().melt(id_vars=feature, var_name="dataset", value_name="share")
        shares[feature] = shares[feature].astype(str)
        ffig = px.bar(shares, x=feature, y="share", color="dataset", barmode="group")

    out = {
        "empty": False, "count": len(new_features), "warning": sample_warning(len(new_features)),
        "kpis": [{"label": "Customers compared", "value": f"{len(new_features):,}"},
                 {"label": "Stable features", "value": str(summary["Stable"])},
                 {"label": "Moderate drift", "value": str(summary["Moderate"])},
                 {"label": "Major drift", "value": str(summary["Major"])}],
        "psi_figure": _plot(fig, "Drift by feature (dashed lines at 0.10 and 0.25)", 120 + 26 * len(table)),
        "table": frame_to_table(table.rename(columns={"psi": "PSI"}).assign(PSI=lambda t: t["PSI"].round(3))),
        "features": features, "feature": feature,
        "feature_figure": _plot(ffig, f"{feature}: training data vs new data", 340), "prediction": None}
    reference_proba = _reference_probabilities(meta["model_name"])
    if reference_proba is not None:
        tiers = meta["risk_thresholds"]
        r = prediction_drift(reference_proba, new_proba, tiers["medium"], tiers["high"])
        d_mean = 100 * (r["new_mean"] - r["reference_mean"])
        d_flag = 100 * (r["new_flagged_share"] - r["reference_flagged_share"])
        d_high = 100 * (r["new_high_share"] - r["reference_high_share"])
        out["prediction"] = {
            "metrics": [
                {"label": "Average churn probability", "value": f"{r['new_mean']:.1%}", "delta": _delta(d_mean, f"{d_mean:+.1f} points vs training")},
                {"label": "Flagged for retention", "value": f"{r['new_flagged_share']:.1%}", "delta": _delta(d_flag, f"{d_flag:+.1f} points")},
                {"label": "High risk", "value": f"{r['new_high_share']:.1%}", "delta": _delta(d_high, f"{d_high:+.1f} points")}],
            "caption": (f"PSI of the probabilities: {r['psi']:.3f}. The reference uses out-of-fold probabilities for the training "
                        "customers. Scores of customers the model trained on are slightly optimistic, so small differences are expected.")}
    return out
