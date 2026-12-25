"""Campaign page: the filter-based ROI panel plus the full campaign simulator."""
import io
from typing import Literal

import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from api.dashboard_common import Filters, apply_filters, frame_to_table
from api.dashboard_data import load_data, test_customer_ids
from api.figstyle import raw_plotly_json
from src.business_metrics import evaluate_flags
from src.campaign import break_even_probability, simulate

router = APIRouter()


class CampaignQuery(BaseModel):
    filters: Filters = Filters()
    # ROI panel (uses the sidebar filters)
    roi_offer_cost: int = Field(25, ge=0, le=200)
    roi_save_rate: int = Field(30, ge=0, le=100)
    # Simulator (uses the whole base or the held-out test set, not the sidebar filters)
    pool: Literal["test", "all"] = "test"
    offer_cost: int = Field(50, ge=5, le=300)
    success_rate: int = Field(25, ge=5, le=80)
    horizon: int = Field(12, ge=3, le=36)
    threshold: float = Field(0.27, ge=0.05, le=0.95)


def priority_list(active, limit: int = 50):
    return active[active["risk_level"] == "High"].sort_values("revenue_at_risk", ascending=False).head(limit)


@router.post("/campaign")
def campaign(q: CampaignQuery) -> dict:
    data, meta = load_data()
    active = apply_filters(data, q.filters).query("churn == 0")
    high = active[active["risk_level"] == "High"]
    count = len(high)
    annual = float(high["revenue_at_risk"].sum()) * 12.0
    cost = count * q.roi_offer_cost
    saved = annual * q.roi_save_rate / 100.0
    roi = {"kpis": [
        {"label": "Targeted high-risk", "value": f"{count:,}", "unit": " customers"},
        {"label": "Total campaign cost", "value": f"${cost:,.0f}", "unit": ""},
        {"label": "Projected annual saved", "value": f"${saved:,.0f}", "unit": ""},
        {"label": "Net ROI", "value": f"{(saved / cost if cost > 0 else 0.0):.1f}x", "unit": "", "accent": True}]}
    top = priority_list(active)
    if count:
        t = top[["customer_id", "churn_probability", "monthly_charges", "revenue_at_risk"]].copy()
        t.columns = ["Customer ID", "Churn risk %", "Monthly charge $", "Annual value at risk $"]
        t["Churn risk %"] = (t["Churn risk %"] * 100).round(1)
        t["Monthly charge $"] = t["Monthly charge $"].round(2)
        t["Annual value at risk $"] = (t["Annual value at risk $"] * 12).round(0)
        roi["priority"] = frame_to_table(t)

    pool = data[data["customer_id"].isin(test_customer_ids())] if q.pool == "test" else data
    success = q.success_rate / 100
    table, sweep, best = simulate(pool, q.threshold, q.offer_cost, success, q.horizon)
    y, charges = pool["churn"].to_numpy(), pool["monthly_charges"].to_numpy()
    sel = evaluate_flags(y, pool["churn_probability"].to_numpy() >= q.threshold, charges,
                         offer_cost=q.offer_cost, success_rate=success, horizon_months=q.horizon)
    notices = []
    if float(sweep["net_benefit"].max()) <= 0:
        notices.append({"kind": "warning", "text": "With these assumptions no threshold beats contacting nobody "
                        "(net benefit 0). Offers cost more than they are expected to save."})
    average = float(charges.mean()) if len(charges) else 0.0
    even = break_even_probability(average, q.offer_cost, success, q.horizon)
    notices.append({"kind": "info", "text": (
        f"A customer paying the average ${average:,.2f} a month is never worth contacting at these settings, "
        "even if they were certain to leave." if even > 1 else
        f"A customer paying the average ${average:,.2f} a month is worth contacting "
        f"when their churn probability is above about {even:.0%}.")})

    fig = go.Figure()
    fig.add_scatter(x=sweep["threshold"], y=sweep["net_benefit"], mode="lines",
                    line={"color": "#c44e52", "width": 3}, name="Net benefit")
    fig.add_hline(y=0, line_color="#9ca3af")
    fig.add_vline(x=q.threshold, line_dash="dash", line_color="#1f2a44",
                  annotation_text=f"selected {q.threshold:.2f}", annotation_position="top left")
    fig.add_vline(x=best, line_dash="dot", line_color="#4c72b0",
                  annotation_text=f"best {best:.2f}", annotation_position="top right")
    fig.update_layout(template="plotly_white", height=380, title="Net benefit by threshold (USD)",
                      xaxis_title="Probability threshold", yaxis_title="Estimated net benefit",
                      margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return {
        "roi": roi, "notices": notices,
        "metrics": [
            {"label": "Customers contacted", "value": f"{sel['flagged']:,}", "help": f"{sel['flagged_pct']}% of the group"},
            {"label": "Churners reached", "value": f"{sel['recall']:.0%}"},
            {"label": "Customers expected to be saved", "value": f"{sel['expected_saved']:,.0f}"},
            {"label": "Estimated net benefit", "value": f"${sel['net_benefit']:,.0f}"},
            {"label": "Best threshold for these assumptions", "value": f"{best:.2f}"}],
        "figure": raw_plotly_json(fig), "strategies": frame_to_table(table),
        "group": {"customers": len(pool), "churned": int(y.sum())},
    }


@router.post("/campaign/priority.csv")
def campaign_csv(filters: Filters) -> Response:
    """'Download campaign CSV': the top 50 high-risk active customers by value at risk."""
    data, _ = load_data()
    top = priority_list(apply_filters(data, filters).query("churn == 0"))
    if top.empty:
        raise HTTPException(status_code=404, detail="No high-risk active customers in the filter")
    buffer = io.StringIO()
    top[["customer_id", "churn_probability", "risk_level", "monthly_charges", "revenue_at_risk"]].to_csv(buffer, index=False)
    return Response(buffer.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="campaign_priority.csv"'})
