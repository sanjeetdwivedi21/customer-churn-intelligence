"""Survival & Value, Personas and Reports."""
import base64
from functools import lru_cache
from typing import Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from api.dashboard_common import Filters, apply_filters, frame_to_table
from api.dashboard_data import load_data, load_shap, model_features, test_customer_ids
from api.figstyle import raw_plotly_json
from src.batch_scoring import build_recommendations
from src.model_card import held_out_metrics
from src.personas import REQUIRED_COLUMNS, build_personas, silhouette_by_k
from src.report_builder import build_report, to_excel, to_pdf
from src.subgroups import add_labels
from src.survival import expected_months_kept, group_summary, group_survival

router = APIRouter()


def _frame_plot(fig, title: str, height: int = 380) -> dict:
    fig.update_layout(template="plotly_white", title=title, height=height, margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return raw_plotly_json(fig)


def _require_customer(customer_id: str) -> None:
    if not (load_data()[0]["customer_id"] == customer_id).any():
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found")


# ---------------------------------------------------------------- Survival & Value
GROUP_COLUMNS = {"Contract": "contract", "Internet service": "internet_service",
                 "Payment method": "payment_method", "Senior citizen": "senior_label",
                 "Dependents": "dependents_label"}
PALETTE = ["#c44e52", "#4c72b0", "#55a868", "#dd8452", "#8172b3"]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


@lru_cache(maxsize=1)
def _labelled() -> pd.DataFrame:
    return add_labels(load_data()[0])


@lru_cache(maxsize=8)
def _curves(column: str):
    labelled = _labelled()
    return group_survival(labelled, column, int(labelled["tenure_months"].max()))


@lru_cache(maxsize=64)
def _summary(column: str, horizon: int) -> pd.DataFrame:
    labelled = _labelled()
    return group_summary(labelled, column, horizon, int(labelled["tenure_months"].max()))


class SurvivalQuery(BaseModel):
    group: Literal["Contract", "Internet service", "Payment method", "Senior citizen", "Dependents"] = "Contract"
    horizon: int = Field(12, ge=3, le=36)
    customer_id: str


@router.post("/survival")
def survival(q: SurvivalQuery) -> dict:
    _require_customer(q.customer_id)
    labelled = _labelled()
    t_max = int(labelled["tenure_months"].max())
    column = GROUP_COLUMNS[q.group]
    curves, horizon = _curves(column), q.horizon
    months = list(range(t_max + 1))
    fig = go.Figure()
    for i, (group, curve) in enumerate(curves.items()):
        color = PALETTE[i % len(PALETTE)]
        fig.add_scatter(x=months, y=curve["ci_high"], mode="lines", line={"width": 0, "shape": "hv"},
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=months, y=curve["ci_low"], mode="lines", line={"width": 0, "shape": "hv"},
                        fill="tonexty", fillcolor=_rgba(color, 0.15), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=months, y=curve["survival"], mode="lines", line={"color": color, "width": 3, "shape": "hv"},
                        name=f"{group} (n={curve['customers']:,})")
    fig.update_layout(template="plotly_white", height=420,
                      title=f"Share of customers still active, by {q.group.lower()} (shaded = 95% interval)",
                      xaxis_title="Tenure (months)", yaxis_title="Share still active", yaxis_range=[0, 1.02],
                      margin={"l": 10, "r": 10, "t": 55, "b": 10}, legend_title_text="")
    summary = _summary(column, horizon)
    survival_table = pd.DataFrame({
        "group": summary["group"], "customers": summary["customers"], "churned": summary["churned"],
        "still active at 12 months": summary["retained_12m"].map("{:.0%}".format),
        "at 24 months": summary["retained_24m"].map("{:.0%}".format),
        "at 36 months": summary["retained_36m"].map("{:.0%}".format),
        "median tenure (months)": summary["median_months"].map(lambda v: "not reached" if pd.isna(v) else f"{v:.0f}")})
    value_fig = px.bar(summary, x="group", y="active_avg_revenue_scaled", text_auto="$,.0f",
                       color_discrete_sequence=["#4c72b0"],
                       labels={"active_avg_revenue_scaled": "Expected revenue ($)", "group": ""},
                       title=f"Average expected revenue per active customer, next {horizon} months")
    value_fig.update_layout(template="plotly_white", height=360, margin={"l": 10, "r": 10, "t": 55, "b": 10})
    value_table = pd.DataFrame({
        "group": summary["group"],
        "avg share of countable months kept": summary["active_avg_retention"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.0%}"),
        f"avg expected revenue, next {horizon} months ($)": summary["active_avg_revenue_scaled"].round(0),
        "share with fewer months counted": summary["active_truncated_pct"].map("{:.0f}%".format)})

    row = labelled[labelled["customer_id"] == q.customer_id].iloc[0]
    customer: dict = {"title": f"Selected customer: {q.customer_id}"}
    if int(row["churn"]) == 1:
        customer |= {"state": "churned"}
    else:
        curve = curves[str(row[column])]
        kept, counted = expected_months_kept(curve["survival"], [int(row["tenure_months"])], horizon)
        months_counted = int(counted[0])
        if months_counted == 0 or pd.isna(kept[0]):
            customer |= {"state": "end"}
        else:
            charge, retention = float(row["monthly_charges"]), float(kept[0]) / months_counted
            customer |= {"state": "ok", "kpis": [
                {"label": f"Expected months kept (of {months_counted} counted)", "value": f"{kept[0]:.1f}"},
                {"label": "Monthly charge", "value": f"${charge:,.2f}"},
                {"label": f"Expected revenue, next {horizon} months", "value": f"${charge * horizon * retention:,.0f}"}],
                "caption": (f"Based on the curve for {q.group.lower()} = {row[column]}. Tenure {int(row['tenure_months'])} months; "
                            f"{months_counted} of the next {horizon} months can be counted, and the result is scaled to the full "
                            "horizon. It uses the group's curve, not the customer's own churn probability.")}
    return {"groups": list(GROUP_COLUMNS), "t_max": t_max, "curve_figure": raw_plotly_json(fig),
            "survival_table": frame_to_table(survival_table), "value_title": f"What is an active customer worth over the next {horizon} months?",
            "value_figure": raw_plotly_json(value_fig), "value_table": frame_to_table(value_table),
            "value_caption": ("For each customer: expected months kept = average of S(tenure + k) / S(tenure) over the next months, "
                              f"using the group's curve. Only months up to the longest observed tenure ({t_max}) can be counted, which "
                              "mostly affects long-tenure customers (many two-year customers). To keep groups comparable, revenue is "
                              "scaled to the full horizon: monthly charge x horizon x the share of countable months the customer is "
                              "expected to stay. That assumes retention after the last observed month is like retention in the counted "
                              "months. Customers already at the end of the data get their group's average share. The Campaign tab "
                              "assumes a saved customer is worth 12 months of their bill; compare that with these numbers."),
            "customer": customer}


# ---------------------------------------------------------------- Personas
SHARE_COLUMNS = {"share_month_to_month": "Month-to-month", "share_fiber": "Fiber optic",
                 "share_electronic_check": "Electronic check", "share_senior": "Senior citizen",
                 "share_partner": "Has partner", "share_dependents": "Has dependents",
                 "share_tech_support": "Has tech support"}


@lru_cache(maxsize=8)
def _personas(k: int):
    return build_personas(load_data()[0][REQUIRED_COLUMNS], k)


@lru_cache(maxsize=1)
def _silhouette() -> pd.DataFrame:
    return silhouette_by_k(load_data()[0][REQUIRED_COLUMNS], range(3, 9))


class PersonaQuery(BaseModel):
    k: int = Field(5, ge=3, le=8)
    customer_id: str


@router.post("/personas")
def personas(q: PersonaQuery) -> dict:
    _require_customer(q.customer_id)
    data, _ = load_data()
    labels, profile = _personas(q.k)
    overall = 100 * float(data["churn"].mean())
    table = pd.DataFrame({
        "persona": profile["persona"], "customers": profile["customers"], "share (%)": profile["share_pct"].round(1),
        "churn rate (%)": profile["churn_rate_pct"].round(1), "avg tenure (months)": profile["avg_tenure"].round(1),
        "avg bill ($)": profile["avg_monthly_charge"].round(2), "active customers": profile["active_customers"],
        "high-risk active": profile["high_risk_active"], "revenue at risk ($/month)": profile["revenue_at_risk"].round(0),
        "suggested focus (rule-based)": profile["suggested_focus"]})
    churn = px.bar(profile, x="persona", y="churn_rate_pct", color="churn_rate_pct", color_continuous_scale="Reds",
                   text_auto=".1f", labels={"churn_rate_pct": "Churn rate (%)", "persona": ""})
    churn.add_hline(y=overall, line_dash="dash", line_color="#9ca3af", annotation_text="overall", annotation_position="top right")
    churn.update_layout(coloraxis_showscale=False)
    revenue = px.bar(profile, x="persona", y="revenue_at_risk", text_auto="$,.0f", color_discrete_sequence=["#1f2a44"],
                     labels={"revenue_at_risk": "Revenue at risk ($/month)", "persona": ""})
    bubble = px.scatter(profile, x="avg_tenure", y="churn_rate_pct", size="customers", color="persona", size_max=60,
                        labels={"avg_tenure": "Average tenure (months)", "churn_rate_pct": "Churn rate (%)"})
    shares = (profile.set_index("persona")[list(SHARE_COLUMNS)] * 100).rename(columns=SHARE_COLUMNS)
    heat = px.imshow(shares, text_auto=".0f", aspect="auto", color_continuous_scale="Blues", labels={"color": "% of group"})
    mine = labels[data["customer_id"] == q.customer_id]
    row = profile[profile["persona"] == mine.iloc[0]].iloc[0]
    return {
        "overall": f"{overall:.1f}", "table": frame_to_table(table),
        "figures": {"churn": _frame_plot(churn, "Churn rate by persona"),
                    "revenue": _frame_plot(revenue, "Monthly revenue at risk by persona (active customers)"),
                    "bubble": _frame_plot(bubble, "Tenure vs churn rate (bubble size = customers)", 420),
                    "heatmap": _frame_plot(heat, "What each group looks like (% of the group with each trait)", 340)},
        "customer": {"title": f"Selected customer: {q.customer_id}", "persona": str(mine.iloc[0]),
                     "churn_rate": f"{row['churn_rate_pct']:.1f}%", "size": f"{int(row['customers']):,}",
                     "focus": str(row["suggested_focus"])}}


@router.get("/personas/silhouette")
def personas_silhouette() -> dict:
    fig = px.bar(_silhouette(), x="k", y="silhouette", text_auto=".2f", color_discrete_sequence=["#4c72b0"],
                 labels={"k": "Number of groups", "silhouette": "Silhouette score"})
    return {"figure": _frame_plot(fig, "Silhouette score by number of groups", 300)}


@router.post("/personas/customers.csv")
def personas_csv(q: PersonaQuery) -> Response:
    data, _ = load_data()
    labels, _ = _personas(q.k)
    csv = data[["customer_id"]].assign(persona=labels.to_numpy()).to_csv(index=False)
    return Response(csv, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="customer_personas.csv"'})


# ---------------------------------------------------------------- Reports
class ReportQuery(BaseModel):
    filters: Filters = Filters()
    levels: list[Literal["High", "Medium"]] = ["High", "Medium"]
    top_n: int = Field(50, ge=10, le=200)


def filter_text(filters: Filters, count: int, total: int, data: pd.DataFrame) -> str:
    contracts = filters.contracts if filters.contracts is not None else sorted(data["contract"].unique())
    internet = filters.internet if filters.internet is not None else sorted(data["internet_service"].unique())
    lo, hi = filters.tenure if filters.tenure is not None else (0, int(data["tenure_months"].max()))
    return (f"{count:,} of {total:,} customers | contract: {', '.join(contracts)} | "
            f"internet service: {', '.join(internet)} | tenure {lo} to {hi} months")


@router.post("/reports/prepare")
def reports_prepare(q: ReportQuery) -> dict:
    data, meta = load_data()
    filtered = apply_filters(data, q.filters)
    if filtered.empty:
        raise HTTPException(status_code=422, detail="No customers match the filters")
    text = filter_text(q.filters, len(filtered), len(data), data)
    active = filtered[filtered["churn"] == 0]
    candidates = active[active["risk_level"].isin(q.levels)].nlargest(q.top_n, "revenue_at_risk")
    contact = build_recommendations(data, model_features(), load_shap().drop(columns="customer_id"), candidates.index)
    held_out = data[data["customer_id"].isin(test_customer_ids())]
    metrics = held_out_metrics(held_out["churn"], held_out["churn_probability"], meta["threshold"])
    report = build_report(filtered, contact, meta, metrics, text)
    preview = None if contact.empty else {
        "count": len(contact),
        "table": frame_to_table(contact[["customer_id", "risk_level", "churn_probability", "revenue_at_risk",
                                         "suggested_action"]].head(10))}
    return {"filter_text": text, "kpis": frame_to_table(report["kpis"]), "findings": list(report["findings"]),
            "contact": preview, "pdf_b64": base64.b64encode(to_pdf(report)).decode(),
            "xlsx_b64": base64.b64encode(to_excel(report)).decode()}
