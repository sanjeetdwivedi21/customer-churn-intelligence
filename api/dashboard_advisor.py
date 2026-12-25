"""AI Retention Advisor: rule-based plan by default, optional LLM plan on demand.

The LLM key (NVIDIA_API_KEY or ANTHROPIC_API_KEY) lives only in this server's environment. The
browser never sees it. Because anyone who can open the dashboard can press the button, LLM calls
are cached per customer and rate-limited so they cannot run up a bill.
"""
import io
import os
import threading
import time
from collections import OrderedDict, deque

import pandas as pd
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from api.dashboard_common import Filters, apply_filters, frame_to_table
from api.dashboard_customer import customer_facts, public, strip
from api.dashboard_data import load_data
from src.ai_recommendations import generate_recommendation, get_provider, load_env

router = APIRouter()
load_env()                                        # also reads a local .env, like the Streamlit app

# What the user is told (the wording is the Streamlit app's own).
MSG_NOT_CONFIGURED = "NVIDIA NIM is not configured (missing API key) — showing the rule-based plan."
MSG_OK = "NVIDIA NIM generated a fresh retention plan."
MSG_FALLBACK = "NVIDIA NIM could not complete the request — showing the rule-based plan."
MSG_FAILED = "NVIDIA NIM request failed — showing the rule-based plan."
MSG_BUSY = "Too many AI requests right now — showing the rule-based plan. Please try again in a minute."
SOURCE_FALLBACK = "Rule-based fallback"


class _LlmGuard:
    """Cache of successful LLM plans (bounded) plus a global per-minute call limit."""

    def __init__(self, per_minute: int, cache_size: int = 500):
        self.per_minute, self.cache_size = per_minute, cache_size
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def cached(self, key: str):
        with self._lock:
            return self._cache.get(key)

    def store(self, key: str, value: dict) -> None:
        with self._lock:
            self._cache[key] = value
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._calls and now - self._calls[0] > 60:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                return False
            self._calls.append(now)
            return True


guard = _LlmGuard(per_minute=int(os.getenv("LLM_MAX_PER_MINUTE", "10")))


def scripts(customer_id: str, rec: dict) -> dict:
    """The email and call script, filled in from the recommendation (same text as app.py)."""
    email = (f"Subject: A loyalty offer to keep you with us\n\n"
             f"Dear customer {customer_id},\n\n"
             f"Thank you for being part of our service. Based on a quick review of your "
             f"account, we would like to offer: {rec['suggested_action']}.\n\n"
             f"Why: {rec['recommendation']}\n\n"
             f"What to expect: {rec['expected_objective']}.\n\n"
             f"To take this up, reply to this email or call us and quote your customer "
             f"ID {customer_id}.\n\nWarm regards,\nRetention Team")
    call = (f"Call script — customer {customer_id}\n\n"
            f"Opening: \"Hello, this is [agent] from the retention team. Do you have "
            f"two minutes?\"\n\n"
            f"Reason for call: {rec['suggested_action']}\n\n"
            f"Talking points: {rec['recommendation']}\n\n"
            f"Offer to make: {rec['suggested_action']}\n"
            f"Expected outcome: {rec['expected_objective']}\n\n"
            f"Closing: \"Would you like me to apply this to your account today?\"")
    return {"email": email, "call": call}


def _payload(customer_id: str, facts: dict, rec: dict, *, ai: bool, notice: str | None) -> dict:
    drivers = facts["drivers_up"] or [{"description": "None above the impact threshold", "impact": 0.0}]
    return {"strip": strip(facts), "badge": "NVIDIA NIM AI" if ai else "Rule-based fallback", "notice": notice,
            "drivers": [{"description": d["description"], "impact": d["impact"]} for d in drivers[:5]],
            "rec": {k: rec[k] for k in ("priority", "suggested_action", "recommendation", "expected_objective")},
            "scripts": scripts(customer_id, rec)}


@router.get("/customer/{customer_id}/advisor")
def advisor(customer_id: str) -> dict:
    """The default plan: fast, rule-based, always available."""
    facts = customer_facts(customer_id)
    rec = generate_recommendation(public(facts), False)
    return _payload(customer_id, facts, rec, ai=False, notice=None) | {"llm_configured": bool(get_provider())}


@router.post("/customer/{customer_id}/advisor/llm")
def advisor_llm(customer_id: str) -> dict:
    """'Generate with LLM': an LLM-written plan, or the rule-based plan plus a notice saying why not."""
    facts = customer_facts(customer_id)
    rules = generate_recommendation(public(facts), False)

    def fallback(message: str) -> dict:
        return _payload(customer_id, facts, rules, ai=False, notice=message)

    if not get_provider():
        return fallback(MSG_NOT_CONFIGURED)
    hit = guard.cached(customer_id)
    if hit is not None:
        return _payload(customer_id, facts, hit, ai=True, notice=None)
    if not guard.allow():
        return fallback(MSG_BUSY)
    try:
        rec = generate_recommendation(public(facts), True)
    except Exception:
        return fallback(MSG_FAILED)
    if str(rec.get("source", "")) == SOURCE_FALLBACK:
        return fallback(MSG_FALLBACK)               # not cached: the next press may succeed
    guard.store(customer_id, rec)
    return _payload(customer_id, facts, rec, ai=True, notice=None)


# ---------- Contact list ----------
class ContactQuery(BaseModel):
    filters: Filters = Filters()
    n: int = Field(20, ge=5, le=100)


def _report(q: ContactQuery) -> pd.DataFrame:
    data, _ = load_data()
    active = apply_filters(data, q.filters).query("churn == 0")
    top = active[active["risk_level"].isin(["High", "Medium"])].nlargest(q.n, "revenue_at_risk")
    rows = [generate_recommendation(public(customer_facts(cid)), False) for cid in top["customer_id"]]
    report = pd.DataFrame(rows)
    if not report.empty:
        report["main_reasons"] = report["main_reasons"].apply("; ".join)
    return report


@router.post("/advisor/contacts")
def contacts(q: ContactQuery) -> dict:
    report = _report(q)
    if report.empty:
        return {"table": None}
    cols = ["customer_id", "churn_probability", "risk_level", "priority", "revenue_at_risk",
            "suggested_action", "expected_objective", "source"]
    return {"table": frame_to_table(report[cols])}


@router.post("/advisor/contacts.csv")
def contacts_csv(q: ContactQuery) -> Response:
    report = _report(q)
    if report.empty:
        raise HTTPException(status_code=404, detail="No High or Medium risk active customers in the filter")
    buffer = io.StringIO()
    report.to_csv(buffer, index=False)
    return Response(buffer.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="retention_recommendations.csv"'})
