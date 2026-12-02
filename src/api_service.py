"""Scoring service behind the API. No web framework here, so it is easy to test.

A customer comes in as a dict in the IBM Telco format. It is validated, scored with the saved
model, explained with SHAP and given a rule-based recommendation. The model prediction and the
recommendation are returned as separate, labelled parts.
"""
import threading

import pandas as pd

from src.ai_recommendations import build_facts, generate_recommendation
from src.batch_scoring import score_batch
from src.config import DB_PATH
from src.explainability import build_explainer
from src.model_training import load_split
from src.prediction import load_artifacts
from src.upload_validation import validate_and_convert

MAX_BATCH = 500

NOTES = ("The probability comes from a statistical model and shows associations, not causes. "
         "The recommendation is rule-based, not an LLM; review it before contacting the customer.")
LIMITATIONS = [
    "Trained on the IBM Telco dataset. Accuracy on other companies' customers is not guaranteed.",
    "Drivers are SHAP values in log-odds: they describe what the model does, not what causes churn.",
    "The decision threshold and risk tiers come from business assumptions, not from the data.",
    "Recommendations are rule-based starting points, not proven actions.",
]


def ensure_database() -> None:
    """Build the SQLite database from the raw CSV if it is missing (SHAP needs training data)."""
    if not DB_PATH.exists():
        from src.db_setup import main as build_database
        if build_database() != 0:
            raise RuntimeError("Could not build the database from data/raw/telco_churn.csv")


class ChurnService:
    def __init__(self, model, metadata: dict, explainer):
        self.model, self.metadata, self.explainer = model, metadata, explainer
        self._lock = threading.Lock()      # one request at a time through SHAP, to be safe

    @classmethod
    def load(cls) -> "ChurnService":
        """Load the saved model and build the SHAP explainer (takes a few seconds)."""
        ensure_database()
        model, metadata = load_artifacts()
        return cls(model, metadata, build_explainer(model, load_split()[0]))

    def info(self) -> dict:
        meta = self.metadata
        return {
            "model_name": meta["model_name"],
            "decision_threshold": meta["threshold"],
            "risk_tiers": meta["risk_thresholds"],
            "trained_at_utc": meta["trained_at_utc"],
            "features": meta["feature_columns"],
            "business_assumptions": meta["assumptions"],
            "limitations": LIMITATIONS,
        }

    def predict(self, records: list[dict]) -> list[dict]:
        """Score customers. Raises ValueError (with a clear message) if the input is not valid."""
        if not records:
            raise ValueError("No customers were sent.")
        if len(records) > MAX_BATCH:
            raise ValueError(f"At most {MAX_BATCH} customers can be scored in one request.")
        clean = validate_and_convert(pd.DataFrame(records))     # UploadError is a ValueError

        with self._lock:
            result, X, grouped = score_batch(clean, self.model, self.metadata, self.explainer)
        threshold = self.metadata["threshold"]

        predictions = []
        for i in result.index:
            facts = build_facts(i, X, result, grouped)
            recommendation = generate_recommendation(facts, use_llm=False)
            predictions.append({
                "customer_id": facts["customer_id"],
                "model_prediction": {
                    "churn_probability": facts["churn_probability"],
                    "risk_level": facts["risk_level"],
                    "flagged_for_retention": bool(facts["churn_probability"] >= threshold),
                    "expected_monthly_revenue_at_risk": facts["revenue_at_risk"],
                },
                "drivers_raising_risk": [{"description": d["description"], "impact": d["impact"]}
                                         for d in facts["drivers_up"]],
                "drivers_lowering_risk": [{"description": d["description"], "impact": d["impact"]}
                                          for d in facts["drivers_down"]],
                "recommendation": {
                    "source": recommendation["source"],
                    "priority": recommendation["priority"],
                    "recommendation": recommendation["recommendation"],
                    "suggested_action": recommendation["suggested_action"],
                    "expected_objective": recommendation["expected_objective"],
                },
                "notes": NOTES,
            })
        return predictions