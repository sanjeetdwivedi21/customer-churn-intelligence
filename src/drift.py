"""Data drift: does new data look like the data the model was trained on?

PSI (population stability index) compares two distributions. Common rule-of-thumb cut-offs:
below 0.10 stable, 0.10 to 0.25 moderate, 0.25 or more major. These are conventions, not laws:
PSI grows when samples are small, and a drift flag only says the model is being used on data
unlike its training data. It does not say the model is wrong.
"""
import numpy as np
import pandas as pd

EPS = 1e-4
STABLE, MODERATE = 0.10, 0.25
MIN_SAMPLE = 200
NUMERIC_FEATURES = ["tenure_months", "monthly_charges"]


def status(psi_value: float) -> str:
    if psi_value < STABLE:
        return "Stable"
    return "Moderate" if psi_value < MODERATE else "Major"


def sample_warning(n: int):
    """A warning when the new sample is too small for PSI to be steady, else None."""
    if n < MIN_SAMPLE:
        return (f"Only {n} customers: PSI is noisy below about {MIN_SAMPLE}, so even a "
                "similar group can look different.")
    return None


def _psi_from_shares(reference: np.ndarray, current: np.ndarray) -> float:
    ref = np.clip(np.asarray(reference, dtype=float), EPS, None)
    cur = np.clip(np.asarray(current, dtype=float), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_categorical(reference, current) -> float:
    ref = pd.Series(reference).value_counts(normalize=True)
    cur = pd.Series(current).value_counts(normalize=True)
    categories = ref.index.union(cur.index)
    return _psi_from_shares(ref.reindex(categories, fill_value=0).to_numpy(),
                            cur.reindex(categories, fill_value=0).to_numpy())


def psi_numeric(reference, current, bins: int = 10) -> float:
    """Bins come from the reference's quantiles, so every bin starts with about the same share."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # nearly constant: compare values as categories
        return psi_categorical(ref, cur)
    edges[0], edges[-1] = -np.inf, np.inf
    return _psi_from_shares(np.histogram(ref, edges)[0] / len(ref),
                            np.histogram(cur, edges)[0] / len(cur))


def feature_drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI and a plain-language detail for every feature the two frames share."""
    rows = []
    for column in [c for c in reference.columns if c in current.columns]:
        if column in NUMERIC_FEATURES:
            value = psi_numeric(reference[column], current[column])
            ks = _ks_statistic(reference[column], current[column])
            detail = (f"mean {reference[column].mean():.1f} -> {current[column].mean():.1f}; "
                      f"largest gap between the distributions {ks:.2f}")
            kind = "numeric"
        else:
            value = psi_categorical(reference[column], current[column])
            ref = reference[column].value_counts(normalize=True)
            cur = current[column].value_counts(normalize=True)
            categories = ref.index.union(cur.index)
            shift = (cur.reindex(categories, fill_value=0) - ref.reindex(categories, fill_value=0))
            biggest = shift.abs().idxmax()
            detail = (f"{biggest}: {ref.get(biggest, 0):.0%} -> {cur.get(biggest, 0):.0%}")
            kind = "category"
        rows.append({"feature": column, "kind": kind, "psi": value, "status": status(value),
                     "detail": detail})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def _ks_statistic(reference, current) -> float:
    """Largest gap between the two cumulative distributions (0 = identical, 1 = no overlap)."""
    from scipy.stats import ks_2samp
    return float(ks_2samp(np.asarray(reference, float), np.asarray(current, float)).statistic)


def prediction_drift(reference_proba, new_proba, medium: float, high: float) -> dict:
    """How the model's own output differs between the two groups."""
    ref = np.asarray(reference_proba, dtype=float)
    new = np.asarray(new_proba, dtype=float)
    return {
        "reference_mean": float(ref.mean()), "new_mean": float(new.mean()),
        "reference_flagged_share": float((ref >= medium).mean()),
        "new_flagged_share": float((new >= medium).mean()),
        "reference_high_share": float((ref >= high).mean()),
        "new_high_share": float((new >= high).mean()),
        "psi": psi_numeric(ref, new),
    }


def drift_summary(table: pd.DataFrame) -> dict:
    counts = table["status"].value_counts()
    return {label: int(counts.get(label, 0)) for label in ("Stable", "Moderate", "Major")}