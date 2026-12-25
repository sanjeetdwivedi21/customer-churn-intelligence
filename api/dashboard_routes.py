"""Endpoints that feed the Next.js dashboard. Pages are added one at a time.

Every endpoint takes the sidebar filters (contract, internet service, tenure range) so the web
dashboard filters exactly like the Streamlit one.
"""
import io
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
import plotly.express as px
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from api.dashboard_common import Filters, apply_filters, cell as _cell, figure as _figure, frame_to_table  # noqa: F401
from api.dashboard_data import load_data, test_customer_ids
from api.figstyle import raw_plotly_json, to_plotly_json
from dashboard import charts
from src.subgroups import GROUPINGS, add_labels, all_group_metrics, gap_summary

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

EXPORT_COLUMNS = ["customer_id", "churn_probability", "risk_level", "monthly_charges",
                  "revenue_at_risk", "contract", "tenure_months"]


@router.get("/meta")
def meta() -> dict:
    """Everything the sidebar needs: filter options and the model badge."""
    data, model = load_data()
    return {
        "model_name": model["model_name"], "threshold": model["threshold"],
        "assumptions": model["assumptions"],
        "risk_thresholds": model["risk_thresholds"], "total": len(data),
        "contracts": sorted(data["contract"].unique()),
        "internet": sorted(data["internet_service"].unique()),
        "tenure_max": int(data["tenure_months"].max()),
    }


@router.post("/customers")
def customers(filters: Filters) -> dict:
    """Customer IDs in the filter, highest risk first (for the 'pick a customer' list)."""
    data, _ = load_data()
    ranked = apply_filters(data, filters).sort_values("churn_probability", ascending=False)
    return {"count": len(ranked), "ids": ranked["customer_id"].tolist()}


@router.get("/customers/{customer_id}/exists")
def customer_exists(customer_id: str) -> dict:
    data, _ = load_data()
    return {"exists": bool((data["customer_id"] == customer_id).any())}


@router.post("/overview")
def overview(filters: Filters) -> dict:
    """Executive Overview: KPI numbers and the four charts."""
    data, _ = load_data()
    filtered = apply_filters(data, filters)
    if filtered.empty:
        return {"count": 0, "total": len(data)}
    active = filtered[filtered["churn"] == 0]
    churned = int(filtered["churn"].sum())
    high_risk = int((active["risk_level"] == "High").sum())
    high_rev = active.loc[active["risk_level"] == "High", "revenue_at_risk"]
    return {
        "count": len(filtered), "total": len(data),
        "kpis": {
            "total": len(filtered),
            "pct_base": 100 * len(filtered) / len(data),
            "churned": churned,
            "churn_rate": 100 * float(filtered["churn"].mean()),
            "high_risk": high_risk,
            "high_risk_share": 100 * high_risk / max(len(active), 1),
            "revenue_at_risk": float(active["revenue_at_risk"].sum()),
            "avg_high_revenue": float(high_rev.mean()) if len(high_rev) else 0.0,
        },
        "figures": {
            "risk_donut": _figure(lambda: charts.risk_donut(active)),
            "revenue_treemap": _figure(lambda: charts.revenue_treemap(active)),
            "gain_curve": _figure(lambda: charts.gain_curve(filtered),
                                  dict(l=10, r=28, t=66, b=46)),
            "contract_churn": _figure(
                lambda: charts.churn_rate_bar(filtered, "contract", "Churn rate by contract"),
                dict(l=10, r=40, t=54, b=46)),
        },
    }


@router.post("/export")
def export_report(filters: Filters) -> Response:
    """The 'Export Report' CSV: filtered customers, highest risk first."""
    data, _ = load_data()
    frame = apply_filters(data, filters).sort_values("churn_probability", ascending=False)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No customers match the filters")
    buffer = io.StringIO()
    frame[EXPORT_COLUMNS].to_csv(buffer, index=False)
    return Response(buffer.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="churn_intelligence_report.csv"'})


# ---------- Customer Analytics ----------
@router.post("/analytics")
def analytics(filters: Filters) -> dict:
    """Customer Analytics: nine charts, all from the filtered customers."""
    data, _ = load_data()
    filtered = apply_filters(data, filters)
    if filtered.empty:
        return {"count": 0}
    active = filtered[filtered["churn"] == 0]
    bar = lambda column, title: (lambda: charts.churn_rate_bar(filtered, column, title))  # noqa: E731
    return {"count": len(filtered), "figures": {
        "heatmap": _figure(lambda: charts.contract_tenure_heatmap(filtered)),
        "distribution": _figure(lambda: charts.churn_distribution(filtered)),
        "scatter": _figure(lambda: charts.risk_scatter(active)),
        "internet": _figure(bar("internet_service", "Churn by internet service")),
        "payment": _figure(bar("payment_method", "Churn by payment method")),
        "tenure_band": _figure(bar("tenure_band", "Churn by tenure band")),
        "tenure_curve": _figure(lambda: charts.tenure_curve(filtered)),
        "revenue": _figure(lambda: charts.revenue_by_contract(filtered)),
    }}


# ---------- Subgroups ----------
TEST_SET = "Held-out test set (honest, small groups)"
ALL_CUSTOMERS = "All customers (in-sample, optimistic, larger groups)"


def _percent(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{100 * value:.1f}%"


@lru_cache(maxsize=2)
def _group_metrics(pool_key: str) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    data, meta = load_data()
    pool = data[data["customer_id"].isin(test_customer_ids())] if pool_key == "test" else data
    return pool, all_group_metrics(add_labels(pool), meta["threshold"]), meta["threshold"]


class SubgroupQuery(BaseModel):
    pool: Literal["test", "all"] = "test"
    grouping: str | None = None


@router.post("/subgroups")
def subgroups(query: SubgroupQuery) -> dict:
    """Subgroups: gap summary, plus recall and calibration for one grouping."""
    if query.grouping is not None and query.grouping not in GROUPINGS:
        raise HTTPException(status_code=422, detail=f"Unknown grouping: {query.grouping}")
    pool, metrics, threshold = _group_metrics(query.pool)
    choice = query.grouping or next(iter(GROUPINGS))
    part = metrics[metrics["grouping"] == choice].copy()
    part["label"] = np.where(part["reliable"], part["group"], part["group"] + " (small group)")

    summary = gap_summary(metrics).rename(columns={
        "highest_recall_group": "highest recall", "lowest_recall_group": "lowest recall",
        "recall_gap_pts": "recall gap (points)",
        "highest_recall_churn_pct": "churn rate of highest-recall group (%)",
        "lowest_recall_churn_pct": "churn rate of lowest-recall group (%)",
        "intervals_overlap": "95% intervals overlap?",
        "largest_calibration_gap_pts": "largest calibration gap (points)"})

    overall_recall = float(((pool["churn_probability"] >= threshold) & (pool["churn"] == 1)).sum()
                           / max(int(pool["churn"].sum()), 1))
    recall_fig = px.bar(
        part.assign(recall_pct=100 * part["recall"], up=100 * (part["recall_high"] - part["recall"]),
                    down=100 * (part["recall"] - part["recall_low"])),
        x="label", y="recall_pct", error_y="up", error_y_minus="down",
        labels={"recall_pct": "Recall (%)", "label": ""},
        title=f"Recall by group: {choice} (bars show the 95% interval)",
        color_discrete_sequence=["#c44e52"])
    recall_fig.add_hline(y=100 * overall_recall, line_dash="dash", line_color="#9ca3af",
                         annotation_text="overall", annotation_position="top right")
    recall_fig.update_layout(template="plotly_white", height=380, margin={"l": 10, "r": 10, "t": 55, "b": 10})

    calibration = part.melt(id_vars="label", value_vars=["avg_predicted_pct", "actual_churn_pct"],
                            var_name="measure", value_name="churn_pct")
    calibration["measure"] = calibration["measure"].map(
        {"avg_predicted_pct": "Average predicted", "actual_churn_pct": "Actual"})
    calibration_fig = px.bar(
        calibration, x="label", y="churn_pct", color="measure", barmode="group",
        labels={"churn_pct": "Churn rate (%)", "label": "", "measure": ""},
        title=f"Predicted vs actual churn rate: {choice}",
        color_discrete_map={"Average predicted": "#4c72b0", "Actual": "#c44e52"})
    calibration_fig.update_layout(template="plotly_white", height=380, margin={"l": 10, "r": 10, "t": 55, "b": 10})

    table = pd.DataFrame({
        "group": part["label"], "customers": part["customers"], "churners": part["churners"],
        "actual churn (%)": part["actual_churn_pct"].round(1),
        "avg predicted (%)": part["avg_predicted_pct"].round(1),
        "calibration gap (pts)": part["calibration_gap_pts"].round(1),
        "flagged (%)": part["flagged_pct"].round(1),
        "recall (95% interval)": [f"{_percent(r)} ({_percent(lo)} to {_percent(hi)})" for r, lo, hi in
                                  zip(part["recall"], part["recall_low"], part["recall_high"])],
        "precision": part["precision"].map(_percent),
        "ROC-AUC": part["roc_auc"].round(3),
    })
    return {
        "pools": {"test": TEST_SET, "all": ALL_CUSTOMERS}, "pool": query.pool,
        "groupings": list(GROUPINGS), "grouping": choice, "threshold": threshold,
        "summary": frame_to_table(summary), "table": frame_to_table(table),
        "figures": {"recall": raw_plotly_json(recall_fig), "calibration": raw_plotly_json(calibration_fig)},
    }


from api.dashboard_advisor import router as _advisor_router  # noqa: E402
from api.dashboard_analysis_pages import router as _analysis_router  # noqa: E402
from api.dashboard_campaign import router as _campaign_router  # noqa: E402
from api.dashboard_model_pages import router as _model_pages_router  # noqa: E402
from api.dashboard_upload import router as _upload_router  # noqa: E402
from api.dashboard_customer import router as _customer_router  # noqa: E402

router.include_router(_customer_router)
router.include_router(_campaign_router)
router.include_router(_advisor_router)
router.include_router(_model_pages_router)
router.include_router(_analysis_router)
router.include_router(_upload_router)
