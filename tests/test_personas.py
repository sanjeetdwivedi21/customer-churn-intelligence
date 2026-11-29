import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR
from src.personas import (REQUIRED_COLUMNS, build_personas, fit_clusters, persona_name,
                          profile_personas, silhouette_by_k, suggested_focus)


def make_customers(n: int = 400, seed: int = 1) -> pd.DataFrame:
    """Random customers in the cleaned database format, with scores, for testing."""
    rng = np.random.default_rng(seed)
    internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[0.45, 0.35, 0.2])
    addon = lambda: np.where(internet == "No", "No internet service",  # noqa: E731
                             rng.choice(["Yes", "No"], n))
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.2, 0.25])
    churn = (rng.random(n) < np.where(contract == "Month-to-month", 0.4, 0.08)).astype(int)
    probability = np.clip(0.1 + 0.4 * (contract == "Month-to-month") + rng.normal(0, 0.05, n), 0.01, 0.99)
    charges = np.where(internet == "Fiber optic", 85, np.where(internet == "DSL", 55, 21)) + rng.normal(0, 5, n)
    return pd.DataFrame({
        "customer_id": [f"C-{i:04d}" for i in range(n)], "churn": churn,
        "churn_probability": probability, "revenue_at_risk": probability * charges,
        "risk_level": np.where(probability >= 0.5, "High", np.where(probability >= 0.27, "Medium", "Low")),
        "monthly_charges": charges, "tenure_months": rng.integers(0, 73, n),
        "senior_citizen": rng.integers(0, 2, n), "has_partner": rng.integers(0, 2, n),
        "has_dependents": rng.integers(0, 2, n), "phone_service": rng.integers(0, 2, n),
        "paperless_billing": rng.integers(0, 2, n), "multiple_lines": rng.choice(["Yes", "No"], n),
        "online_security": addon(), "online_backup": addon(), "device_protection": addon(),
        "tech_support": addon(), "streaming_tv": addon(), "streaming_movies": addon(),
        "contract": contract, "internet_service": internet,
        "payment_method": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                      "Credit card (automatic)"], n),
    })


def blank_profile(**overrides) -> dict:
    base = {"avg_tenure": 30, "share_fiber": 0, "share_dsl": 0, "share_no_internet": 0,
            "share_month_to_month": 0, "share_one_year": 0, "share_two_year": 0,
            "share_electronic_check": 0, "churn_rate_pct": 26.5}
    return {**base, **overrides}


# ---------- naming and focus ----------

def test_persona_names_describe_the_profile():
    assert persona_name(blank_profile(avg_tenure=5, share_fiber=0.8, share_month_to_month=0.9)) \
        == "New fiber month-to-month"
    assert persona_name(blank_profile(avg_tenure=60, share_dsl=0.6, share_two_year=0.7)) \
        == "Long-tenure DSL two-year"
    assert persona_name(blank_profile(avg_tenure=24, share_no_internet=0.9, share_one_year=0.6)) \
        == "Mid-tenure no-internet one-year"
    assert persona_name(blank_profile()) == "Mid-tenure mixed-service mixed-contract"


def test_suggested_focus_rules():
    new_risky = blank_profile(avg_tenure=6, share_fiber=0.7, share_month_to_month=0.9,
                              share_electronic_check=0.6, churn_rate_pct=55)
    text = suggested_focus(new_risky, 26.5)
    assert "check-in call" in text and "fiber" in text and "automatic payment" not in text  # first two only
    assert suggested_focus(blank_profile(share_two_year=0.9, churn_rate_pct=2), 26.5).startswith("Low churn")
    assert suggested_focus(blank_profile(churn_rate_pct=26), 26.5).startswith("No standard action")
    assert "contract incentive" in suggested_focus(
        blank_profile(avg_tenure=40, share_month_to_month=0.8, churn_rate_pct=30), 26.5)


# ---------- profiles ----------

def test_profile_numbers_by_hand():
    df = make_customers(n=6)
    df = df.assign(churn=[1, 0, 0, 1, 0, 0], monthly_charges=[100, 50, 50, 80, 20, 20],
                   revenue_at_risk=[0.0, 10.0, 20.0, 0.0, 5.0, 5.0],
                   risk_level=["High", "High", "Low", "High", "Low", "Medium"],
                   contract=["Month-to-month"] * 3 + ["Two year"] * 3)
    profile = profile_personas(df, [0, 0, 0, 1, 1, 1])
    first = profile[profile["cluster"] == 0].iloc[0]
    second = profile[profile["cluster"] == 1].iloc[0]
    assert first["customers"] == 3 and first["churn_rate_pct"] == pytest.approx(100 / 3)
    assert second["churn_rate_pct"] == pytest.approx(100 / 3)
    assert first["active_customers"] == 2 and first["high_risk_active"] == 1
    assert first["revenue_at_risk"] == 30 and second["revenue_at_risk"] == 10
    assert first["share_month_to_month"] == 1 and second["share_two_year"] == 1
    assert profile["share_pct"].sum() == pytest.approx(100)


def test_profile_is_sorted_by_churn_and_names_are_unique():
    df = make_customers(n=300)
    profile = profile_personas(df, np.arange(300) % 4)
    assert profile["churn_rate_pct"].is_monotonic_decreasing
    assert profile["persona"].is_unique and profile["persona"].iloc[0].startswith("P1:")


# ---------- clustering ----------

def test_build_personas_labels_every_customer_and_is_reproducible():
    df = make_customers()
    labels, profile = build_personas(df, 4)
    again, _ = build_personas(df, 4)
    assert len(labels) == len(df) and labels.notna().all()
    assert set(labels) == set(profile["persona"]) and len(profile) == 4
    assert labels.equals(again)
    assert profile["customers"].sum() == len(df)


def test_clusters_do_not_depend_on_churn():
    df = make_customers()
    flipped = df.assign(churn=1 - df["churn"])
    assert (fit_clusters(df, 4) == fit_clusters(flipped, 4)).all()


def test_silhouette_scores_are_valid():
    scores = silhouette_by_k(make_customers(), range(3, 6), sample_size=200)
    assert list(scores["k"]) == [3, 4, 5]
    assert scores["silhouette"].between(-1, 1).all()


needs_data = pytest.mark.skipif(
    not (DB_PATH.exists() and (MODELS_DIR / "final_model.joblib").exists()
         and (PROCESSED_DIR / "scored_customers.csv").exists()),
    reason="Build the project first (db_setup, model_tuning, explainability)")


@needs_data
def test_real_data_personas_add_up():
    from src.data_preprocessing import load_features
    data = load_features().merge(
        pd.read_csv(PROCESSED_DIR / "scored_customers.csv")[["customer_id", "churn_probability",
                                                             "risk_level", "revenue_at_risk"]],
        on="customer_id", validate="one_to_one")
    labels, profile = build_personas(data[REQUIRED_COLUMNS], 5)
    assert labels.notna().all() and len(profile) == 5
    assert profile["customers"].sum() == 7043
    assert round((profile["customers"] * profile["churn_rate_pct"] / 100).sum()) == 1869
    active = data[data["churn"] == 0]
    assert profile["revenue_at_risk"].sum() == pytest.approx(active["revenue_at_risk"].sum())
    assert profile["churn_rate_pct"].is_monotonic_decreasing