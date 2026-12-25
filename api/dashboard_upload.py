"""Upload & Score: score a customer CSV with the saved model, and compare it with training data.

Files are processed in memory and never written to disk. A scored upload is kept in a small
in-memory store (few entries, short lifetime) so the page can ask follow-up questions about it
(customer detail, contact list, downloads) without re-sending the file. With several server
workers each one has its own store, so run the API as a single worker (the default).
"""
import io
import threading
import time
import uuid
from collections import OrderedDict
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score

from api.dashboard_common import frame_to_table
from api.dashboard_data import ensure_database
from api.figstyle import raw_plotly_json
from dashboard import charts
from src.ai_recommendations import build_facts, generate_recommendation
from src.batch_scoring import build_recommendations, score_batch
from src.explainability import build_explainer, describe_feature
from src.model_training import load_split
from src.prediction import load_artifacts, prepare_features, score_customers
from src.upload_validation import (MAX_ROWS, REQUIRED_COLUMNS, UploadError, read_upload, sample_template,
                                   validate_and_convert)

router = APIRouter()
MAX_BYTES = 8 * 1024 * 1024               # 10,000 rows is about 1.5 MB, so this is generous
HONEST_AUC_NOTE = ("If your file contains customers the model was trained on (such as the original Telco file), "
                   "these numbers are optimistic. The honest test-set result is ROC-AUC 0.840.")


class Store:
    """A few uploads, each kept for a limited time. Oldest entries are dropped first."""

    def __init__(self, max_entries: int = 3, ttl_seconds: int = 1800):
        self.max_entries, self.ttl = max_entries, ttl_seconds
        self._items: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, value: object) -> str:
        key = uuid.uuid4().hex
        with self._lock:
            self._purge()
            self._items[key] = (time.monotonic(), value)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return key

    def get(self, key: str):
        with self._lock:
            self._purge()
            item = self._items.get(key)
        if item is None:
            raise HTTPException(status_code=404, detail="This upload has expired. Please upload the file again.")
        return item[1]

    def _purge(self) -> None:
        now = time.monotonic()
        for key in [k for k, (t, _) in self._items.items() if now - t > self.ttl]:
            del self._items[key]


scored_uploads = Store()                   # full scoring results (Upload & Score page)
drift_uploads = Store()                    # features and probabilities only (Monitoring page)


@lru_cache(maxsize=1)
def get_scoring_assets():
    """Model, metadata and SHAP explainer (background = training set), built once per process."""
    ensure_database()                      # load_split() reads the SQLite file; build it on a fresh deploy
    model, metadata = load_artifacts()
    return model, metadata, build_explainer(model, load_split()[0])


async def read_clean(file: UploadFile) -> pd.DataFrame:
    """Read and validate an uploaded CSV. Problems become HTTP errors with the message to show."""
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        return validate_and_convert(read_upload(io.BytesIO(content)))
    except UploadError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/upload/info")
def info() -> dict:
    return {"max_rows": MAX_ROWS, "required_columns": ", ".join(REQUIRED_COLUMNS)}


@router.get("/upload/sample.csv")
def sample() -> Response:
    return Response(sample_template(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="sample_customers.csv"'})


@router.post("/upload/score")
async def score_upload(file: UploadFile = File(...)) -> dict:
    clean = await read_clean(file)
    try:
        model, metadata, explainer = get_scoring_assets()
        result, X, grouped = score_batch(clean, model, metadata, explainer)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {error}") from error

    has_labels = "actual_churn" in result.columns
    pool = result[result["actual_churn"] == 0] if has_labels else result
    kpis = [
        {"label": "Customers scored", "value": f"{len(result):,}", "sub": "rows in your file", "color": "#4c72b0"},
        {"label": "High risk", "value": f"{int((pool['risk_level'] == 'High').sum()):,}", "sub": "can still be retained", "color": "#c44e52"},
        {"label": "Medium risk", "value": f"{int((pool['risk_level'] == 'Medium').sum()):,}", "sub": "above the model threshold", "color": "#dd8452"},
        {"label": "Monthly revenue at risk", "value": f"${pool['revenue_at_risk'].sum():,.0f}", "sub": "probability x charge (estimate)", "color": "#1f2a44"}]
    performance = None
    if has_labels and result["actual_churn"].nunique() == 2:
        flagged = result["churn_probability"] >= metadata["threshold"]
        churned = result["actual_churn"] == 1
        performance = {"metrics": [
            {"label": "ROC-AUC", "value": f"{roc_auc_score(result['actual_churn'], result['churn_probability']):.3f}"},
            {"label": "Recall at model threshold", "value": f"{(flagged & churned).sum() / churned.sum():.1%}"},
            {"label": "Precision at model threshold", "value": f"{(flagged & churned).sum() / max(flagged.sum(), 1):.1%}"}],
            "caption": HONEST_AUC_NOTE}
    candidates = int(pool["risk_level"].isin(["High", "Medium"]).sum())
    upload_id = scored_uploads.put({"result": result, "X": X, "grouped": grouped, "pool": pool})
    return {
        "upload_id": upload_id, "count": len(result), "has_labels": has_labels, "kpis": kpis, "performance": performance,
        "figures": None if pool.empty else {"donut": raw_plotly_json(charts.risk_donut(pool)),
                                            "treemap": raw_plotly_json(charts.revenue_treemap(pool))},
        "ids": result.sort_values("churn_probability", ascending=False)["customer_id"].tolist(),
        "contacts": {"candidates": candidates, "max": min(500, candidates), "default": min(20, candidates)}}


@router.get("/upload/{upload_id}/customer/{customer_id}")
def upload_customer(upload_id: str, customer_id: str) -> dict:
    s = scored_uploads.get(upload_id)
    result, X, grouped = s["result"], s["X"], s["grouped"]
    matches = result.index[result["customer_id"] == customer_id]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' is not in this upload")
    i = int(matches[0])
    facts = build_facts(i, X, result, grouped)
    x = X.iloc[i]
    descriptions = {f: describe_feature(f, x[f]) for f in grouped.columns}
    rec = generate_recommendation(facts, use_llm=False)
    return {
        "metrics": [{"label": "Churn probability", "value": f"{facts['churn_probability']:.0%}"},
                    {"label": "Risk level", "value": str(facts["risk_level"])},
                    {"label": "Revenue at risk", "value": f"${facts['revenue_at_risk']:,.2f}"}],
        "figure": raw_plotly_json(charts.shap_waterfall(grouped.iloc[i], descriptions)),
        "rec": {k: rec[k] for k in ("source", "priority", "recommendation", "suggested_action", "expected_objective")}}


class ContactQuery(BaseModel):
    n: int = Field(20, ge=1, le=500)


def _contact_report(upload_id: str, n: int) -> pd.DataFrame | None:
    s = scored_uploads.get(upload_id)
    candidates = s["pool"][s["pool"]["risk_level"].isin(["High", "Medium"])]
    if candidates.empty:
        return None
    top = candidates.nlargest(min(n, len(candidates)), "revenue_at_risk")
    return build_recommendations(s["result"], s["X"], s["grouped"], top.index)


@router.post("/upload/{upload_id}/contacts")
def upload_contacts(upload_id: str, q: ContactQuery) -> dict:
    report = _contact_report(upload_id, q.n)
    if report is None:
        return {"table": None}
    return {"table": frame_to_table(report[["customer_id", "churn_probability", "risk_level", "priority",
                                            "revenue_at_risk", "suggested_action", "expected_objective", "source"]])}


def _csv(text: str, filename: str) -> Response:
    return Response(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.post("/upload/{upload_id}/contacts.csv")
def upload_contacts_csv(upload_id: str, q: ContactQuery) -> Response:
    report = _contact_report(upload_id, q.n)
    if report is None:
        raise HTTPException(status_code=404, detail="No High or Medium risk customers in this file")
    return _csv(report.to_csv(index=False), "upload_recommendations.csv")


@router.post("/upload/{upload_id}/scores.csv")
def upload_scores_csv(upload_id: str) -> Response:
    return _csv(scored_uploads.get(upload_id)["result"].to_csv(index=False), "upload_scores.csv")


# ---- Monitoring: compare an uploaded CSV with the training data (no SHAP needed) ----
@router.post("/monitoring/upload")
async def monitoring_upload(file: UploadFile = File(...)) -> dict:
    clean = await read_clean(file)
    try:
        model, metadata = load_artifacts()
        features = prepare_features(clean).reset_index(drop=True)
        proba = score_customers(clean, model, metadata)["churn_probability"].to_numpy()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {error}") from error
    return {"upload_id": drift_uploads.put({"features": features, "proba": proba}), "count": len(features)}
