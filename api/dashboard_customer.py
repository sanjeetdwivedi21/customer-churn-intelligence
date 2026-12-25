"""Customer-focused pages: Churn Prediction, Explainable AI and What-if."""
import math

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.dashboard_common import figure
from api.dashboard_data import load_data, load_shap, model_features
from dashboard import charts
from src.explainability import describe_feature

router = APIRouter()
MIN_IMPACT = 0.05
LEVERS = [("contract", "Contract"), ("payment_method", "Payment method"), ("tech_support", "Tech support"),
          ("online_security", "Online security"), ("paperless_billing", "Paperless billing")]


def customer_facts(customer_id: str) -> dict:
    """Facts for one customer from saved scores and SHAP (same as customer_facts in app.py)."""
    data, _ = load_data()
    shap_df = load_shap()
    matches = data.index[data["customer_id"] == customer_id]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found")
    i = matches[0]
    columns = [c for c in shap_df.columns if c != "customer_id"]
    x, contrib, row = model_features().iloc[i], shap_df.iloc[i][columns], data.iloc[i]

    def pick(series):
        return [{"feature": f, "description": describe_feature(f, x[f]), "impact": round(float(v), 3)}
                for f, v in series.items()]

    return {
        "customer_id": customer_id,
        "churn_probability": float(row["churn_probability"]), "risk_level": str(row["risk_level"]),
        "monthly_charges": float(row["monthly_charges"]), "revenue_at_risk": float(row["revenue_at_risk"]),
        "profile": {"tenure_months": int(x["tenure_months"]), "contract": str(x["contract"]),
                    "internet_service": str(x["internet_service"]),
                    "payment_method": str(x["payment_method"]),
                    "has_tech_support": bool(x["tech_support"]),
                    "has_online_security": bool(x["online_security"])},
        "drivers_up": pick(contrib[contrib >= MIN_IMPACT].sort_values(ascending=False).head(5)),
        "drivers_down": pick(contrib[contrib <= -MIN_IMPACT].sort_values().head(3)),
        "_contrib": contrib, "_x": x, "_churned": int(row["churn"]), "_columns": columns,
    }


def public(facts: dict) -> dict:
    return {k: v for k, v in facts.items() if not k.startswith("_")}


def strip(facts: dict) -> dict:
    """The compact customer strip shown at the top of every customer page."""
    return {"customer_id": facts["customer_id"], "risk_level": facts["risk_level"],
            "tenure_months": facts["profile"]["tenure_months"], "monthly_charges": facts["monthly_charges"],
            "churned": bool(facts["_churned"])}


@router.get("/customer/{customer_id}/prediction")
def prediction(customer_id: str) -> dict:
    """Churn Prediction: gauge, money figures and the main drivers for one customer."""
    facts = customer_facts(customer_id)
    medium, high = load_data()[1]["risk_thresholds"]["medium"], load_data()[1]["risk_thresholds"]["high"]
    return {"strip": strip(facts), "facts": public(facts), "medium": medium, "high": high,
            "figures": {"gauge": figure(lambda: charts.probability_gauge(facts["churn_probability"], medium, high),
                                        dict(l=20, r=40, t=54, b=46))}}


@router.get("/customer/{customer_id}/explain")
def explain(customer_id: str) -> dict:
    """Explainable AI: model-wide importance next to this customer's SHAP drivers."""
    facts = customer_facts(customer_id)
    descriptions = {f: describe_feature(f, facts["_x"][f]) for f in facts["_columns"]}
    return {"strip": strip(facts), "figures": {
        "global": figure(lambda: charts.shap_global_bar(load_shap())),
        "waterfall": figure(lambda: charts.shap_waterfall(facts["_contrib"], descriptions))}}


# ---------- What-if ----------
def _label(value) -> str:
    return "Yes" if value is True else "No" if value is False else str(value)


def _py(value):
    """numpy scalars -> plain Python, so they survive JSON."""
    return value.item() if hasattr(value, "item") else value


@router.get("/customer/{customer_id}/whatif")
def whatif_levers(customer_id: str) -> dict:
    """The five levers with their options and the customer's current value for each."""
    facts = customer_facts(customer_id)
    x_all = model_features()
    levers = []
    for feature, title in LEVERS:
        options = sorted(x_all[feature].dropna().unique().tolist(), key=str)
        levers.append({"feature": feature, "label": title, "current": _py(facts["_x"][feature]),
                       "options": [{"value": _py(v), "label": _label(v)} for v in options]})
    return {"strip": strip(facts), "levers": levers}


class WhatIf(BaseModel):
    values: dict[str, str | int | float | bool]


@router.post("/customer/{customer_id}/whatif")
def whatif_simulate(customer_id: str, body: WhatIf) -> dict:
    """SHAP-decomposition estimate of churn risk after changing the levers (as in app.py):
    start from the customer's real log-odds, remove the model's own contribution for each lever
    and add back the average contribution of the chosen value."""
    facts = customer_facts(customer_id)
    x_all, shap_df = model_features(), load_shap()
    contrib = facts["_contrib"]
    p0 = facts["churn_probability"]
    z0 = math.log(p0 / (1.0 - p0)) if 0.0 < p0 < 1.0 else 0.0
    base = z0 - float(contrib.sum())

    def mean_shap(feature: str, value) -> float:
        mask = x_all[feature].values == value
        return float(shap_df[feature].values[mask].mean()) if mask.sum() else float(contrib[feature])

    missing = [f for f, _ in LEVERS if f not in body.values]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing levers: {missing}")
    z_sim = base + sum(mean_shap(f, body.values[f]) for f, _ in LEVERS)
    p_sim = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-z_sim))))
    delta = p_sim - p0
    return {"baseline": p0, "simulated": p_sim, "delta_pct": (delta / p0 * 100.0) if p0 > 0 else 0.0,
            "is_drop": delta < 0,
            "annual_protected": facts["monthly_charges"] * 12.0 * max(0.0, p0 - p_sim)}
