"""Data loading for the web dashboard API. Same data as dashboard/data.py, without Streamlit."""
import json
from functools import lru_cache

import pandas as pd

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR
from src.data_preprocessing import load_features


def ensure_database() -> None:
    """Build the SQLite database from the raw CSV if it is missing (fresh deploy)."""
    if not DB_PATH.exists():
        from src.db_setup import main as build_database
        if build_database() != 0:
            raise RuntimeError("Could not build the database from data/raw/telco_churn.csv")


@lru_cache(maxsize=1)
def load_data() -> tuple[pd.DataFrame, dict]:
    """Return (customers merged with scores, model metadata). Cached for the process."""
    scored_path = PROCESSED_DIR / "scored_customers.csv"
    meta_path = MODELS_DIR / "model_metadata.json"
    for path in (scored_path, meta_path):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found. Run: python -m src.model_tuning, "
                                    "then python -m src.explainability")
    ensure_database()
    features = load_features()
    scored = pd.read_csv(scored_path).drop(columns=["monthly_charges"])
    data = features.merge(scored, on="customer_id", how="inner", validate="one_to_one")
    if len(data) != len(features):
        raise RuntimeError("Scores do not match the database. Re-run: python -m src.explainability")
    data["status"] = data["churn"].map({0: "Active", 1: "Churned"})
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return data, meta


@lru_cache(maxsize=1)
def test_customer_ids() -> frozenset[str]:
    """IDs of the customers the model never saw during training (the held-out test set)."""
    from src.data_preprocessing import load_customers
    from src.model_training import load_split
    ensure_database()
    _, X_test, _, _ = load_split()
    return frozenset(load_customers().loc[X_test.index, "customer_id"].tolist())


@lru_cache(maxsize=1)
def load_shap() -> pd.DataFrame:
    """SHAP value per customer and feature (saved by python -m src.explainability)."""
    path = PROCESSED_DIR / "shap_values.csv"
    if not path.exists():
        raise FileNotFoundError("shap_values.csv not found. Run: python -m src.explainability")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def model_features() -> pd.DataFrame:
    """The model's input columns for every customer, row-aligned with load_data()[0]."""
    from src.prediction import prepare_features
    return prepare_features(load_data()[0]).reset_index(drop=True)


_ensure_database = ensure_database          # old name, kept for compatibility
