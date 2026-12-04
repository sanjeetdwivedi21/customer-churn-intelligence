import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH
from src.drift import (feature_drift_table, drift_summary, prediction_drift, psi_categorical,
                       psi_numeric, sample_warning, status)


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    n = 3000

    def make(tenure_shift=0.0, contract_p=(0.55, 0.2, 0.25)):
        return pd.DataFrame({
            "tenure_months": np.clip(rng.normal(32 + tenure_shift, 20, n), 0, 72).round(),
            "monthly_charges": rng.normal(65, 30, n).clip(18, 119),
            "contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=list(contract_p)),
            "senior_citizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
        })
    return make


def test_identical_distributions_have_no_drift():
    values = np.random.default_rng(1).normal(size=2000)
    assert psi_numeric(values, values) == pytest.approx(0, abs=1e-9)
    labels = ["a", "b", "c"] * 100
    assert psi_categorical(labels, labels) == pytest.approx(0, abs=1e-9)


def test_a_shifted_numeric_feature_has_large_psi():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 3000)
    assert psi_numeric(reference, rng.normal(0.1, 1, 3000)) < 0.10      # tiny shift
    assert psi_numeric(reference, rng.normal(2.0, 1, 3000)) > 0.25      # big shift


def test_categorical_psi_by_hand():
    # reference 50/50, new 80/20: (0.8-0.5) ln(0.8/0.5) + (0.2-0.5) ln(0.2/0.5)
    expected = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    reference = ["a"] * 50 + ["b"] * 50
    assert psi_categorical(reference, ["a"] * 80 + ["b"] * 20) == pytest.approx(expected)


def test_a_category_missing_from_one_side_does_not_crash():
    value = psi_categorical(["a"] * 100, ["a"] * 50 + ["new"] * 50)
    assert np.isfinite(value) and value > 0.25


def test_status_cut_offs():
    assert [status(v) for v in (0.0, 0.099, 0.10, 0.249, 0.25, 1.0)] == [
        "Stable", "Stable", "Moderate", "Moderate", "Major", "Major"]


def test_same_distribution_is_stable_and_a_shift_is_caught(frames):
    reference = frames()
    same = feature_drift_table(reference, frames())
    assert (same["status"] == "Stable").all()

    shifted = feature_drift_table(reference, frames(tenure_shift=-20, contract_p=(0.9, 0.05, 0.05)))
    by_feature = shifted.set_index("feature")
    assert by_feature.loc["contract", "status"] == "Major"
    assert by_feature.loc["tenure_months", "status"] in {"Moderate", "Major"}
    assert by_feature.loc["senior_citizen", "status"] == "Stable"       # unchanged feature
    assert shifted["psi"].is_monotonic_decreasing
    assert "Month-to-month" in by_feature.loc["contract", "detail"]


def test_table_only_covers_shared_columns(frames):
    reference, current = frames(), frames().drop(columns=["senior_citizen"])
    assert "senior_citizen" not in set(feature_drift_table(reference, current)["feature"])


def test_prediction_drift_by_hand():
    result = prediction_drift([0.1, 0.2, 0.3, 0.6], [0.5, 0.6, 0.7, 0.8], medium=0.27, high=0.5)
    assert result["reference_mean"] == pytest.approx(0.30) and result["new_mean"] == pytest.approx(0.65)
    assert result["reference_flagged_share"] == 0.5 and result["new_flagged_share"] == 1.0
    assert result["reference_high_share"] == 0.25 and result["new_high_share"] == 1.0


def test_summary_and_sample_warning(frames):
    table = feature_drift_table(frames(), frames(contract_p=(0.9, 0.05, 0.05)))
    summary = drift_summary(table)
    assert sum(summary.values()) == len(table) and summary["Major"] >= 1
    assert sample_warning(50) and sample_warning(5000) is None


@pytest.mark.skipif(not DB_PATH.exists(), reason="Run python -m src.db_setup first")
def test_real_test_set_is_stable_and_a_filtered_group_is_not():
    from src.data_preprocessing import load_customers
    from src.model_training import load_split
    from src.prediction import prepare_features

    X_train, X_test, _, _ = load_split()
    assert (feature_drift_table(X_train, X_test)["status"] == "Stable").all()

    month_to_month = prepare_features(load_customers().query("contract == 'Month-to-month'"))
    table = feature_drift_table(X_train, month_to_month).set_index("feature")
    assert table.loc["contract", "status"] == "Major"