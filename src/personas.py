"""Customer personas: descriptive groups found by KMeans on customer attributes.

The clustering never sees churn. Churn rate, revenue at risk and the suggested focus are
measured afterwards, for each group. Names are generated from each group's average profile.
Personas depend on the number of groups chosen and on the method (KMeans on scaled numbers and
one-hot categories), so treat them as a way to describe the customer base, not as natural types.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED
from src.feature_engineering import BINARY_FEATURES, CATEGORICAL_FEATURES
from src.prediction import prepare_features

CLUSTER_NUMERIC = ["tenure_months", "monthly_charges"]
REQUIRED_COLUMNS = [
    "customer_id", "churn", "churn_probability", "revenue_at_risk", "risk_level",
    "monthly_charges", "tenure_months", "senior_citizen", "has_partner", "has_dependents",
    "phone_service", "paperless_billing", "multiple_lines", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies", "contract",
    "internet_service", "payment_method",
]


# ---------- Clustering ----------

def cluster_matrix(df: pd.DataFrame) -> np.ndarray:
    """Scaled numbers, 0/1 flags and one-hot categories. Churn is not used."""
    features = prepare_features(df)
    transformer = ColumnTransformer([
        ("num", StandardScaler(), CLUSTER_NUMERIC),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(sparse_output=False), CATEGORICAL_FEATURES),
    ])
    return transformer.fit_transform(features)


def fit_clusters(df: pd.DataFrame, k: int, seed: int = RANDOM_SEED) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(cluster_matrix(df))


def silhouette_by_k(df: pd.DataFrame, ks, sample_size: int = 2000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Silhouette score for each number of groups (higher = better separated, max 1)."""
    matrix = cluster_matrix(df)
    rows = []
    for k in ks:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)
        score = silhouette_score(matrix, labels, sample_size=min(sample_size, len(matrix)),
                                 random_state=seed)
        rows.append({"k": int(k), "silhouette": float(score)})
    return pd.DataFrame(rows)


# ---------- Naming and suggested focus ----------

def persona_name(profile) -> str:
    """A short name from the group's average profile (works with a dict or a row)."""
    tenure = ("New" if profile["avg_tenure"] <= 12
              else "Mid-tenure" if profile["avg_tenure"] <= 36 else "Long-tenure")
    if profile["share_fiber"] >= 0.5:
        internet = "fiber"
    elif profile["share_dsl"] >= 0.5:
        internet = "DSL"
    elif profile["share_no_internet"] >= 0.5:
        internet = "no-internet"
    else:
        internet = "mixed-service"
    if profile["share_month_to_month"] >= 0.5:
        contract = "month-to-month"
    elif profile["share_two_year"] >= 0.5:
        contract = "two-year"
    elif profile["share_one_year"] >= 0.5:
        contract = "one-year"
    else:
        contract = "mixed-contract"
    return f"{tenure} {internet} {contract}"


def suggested_focus(profile, overall_churn_pct: float) -> str:
    """Rule-based starting points from the group's profile. They are ideas to test, not proven."""
    actions = []
    if profile["share_month_to_month"] >= 0.5 and profile["avg_tenure"] <= 18:
        actions.append("proactive check-in call and a one- or two-year contract incentive")
    elif profile["share_month_to_month"] >= 0.5:
        actions.append("one- or two-year contract incentive")
    if profile["share_fiber"] >= 0.5 and profile["churn_rate_pct"] > overall_churn_pct:
        actions.append("review whether the fiber plan fits their needs")
    if profile["share_electronic_check"] >= 0.5:
        actions.append("encourage automatic payment")
    if not actions:
        if profile["churn_rate_pct"] <= 0.5 * overall_churn_pct:
            return "Low churn: avoid unneeded discounts and keep monitoring"
        return "No standard action matches: monitor and review"
    return actions[0].capitalize() + ("; " + actions[1] if len(actions) > 1 else "")


# ---------- Profiles ----------

def profile_personas(df: pd.DataFrame, labels) -> pd.DataFrame:
    """One row per group, sorted by churn rate (highest first), with a persona name and focus.

    df needs the REQUIRED_COLUMNS. Revenue at risk and high-risk counts cover active customers.
    """
    d = df.assign(cluster=np.asarray(labels))
    overall = 100 * float(d["churn"].mean())
    rows = []
    for cluster, part in d.groupby("cluster"):
        active = part[part["churn"] == 0]
        rows.append({
            "cluster": int(cluster),
            "customers": len(part),
            "share_pct": 100 * len(part) / len(d),
            "churn_rate_pct": 100 * float(part["churn"].mean()),
            "avg_tenure": float(part["tenure_months"].mean()),
            "avg_monthly_charge": float(part["monthly_charges"].mean()),
            "share_month_to_month": float((part["contract"] == "Month-to-month").mean()),
            "share_one_year": float((part["contract"] == "One year").mean()),
            "share_two_year": float((part["contract"] == "Two year").mean()),
            "share_fiber": float((part["internet_service"] == "Fiber optic").mean()),
            "share_dsl": float((part["internet_service"] == "DSL").mean()),
            "share_no_internet": float((part["internet_service"] == "No").mean()),
            "share_electronic_check": float((part["payment_method"] == "Electronic check").mean()),
            "share_senior": float(part["senior_citizen"].mean()),
            "share_partner": float(part["has_partner"].mean()),
            "share_dependents": float(part["has_dependents"].mean()),
            "share_tech_support": float((part["tech_support"] == "Yes").mean()),
            "active_customers": len(active),
            "high_risk_active": int((active["risk_level"] == "High").sum()),
            "revenue_at_risk": float(active["revenue_at_risk"].sum()),
        })
    profile = (pd.DataFrame(rows).sort_values("churn_rate_pct", ascending=False)
                                 .reset_index(drop=True))

    names = [persona_name(row) for _, row in profile.iterrows()]
    seen = {}
    for i, name in enumerate(names):          # make names unique when two groups look alike
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[i] = f"{name} ({seen[name]})"
    profile["name"] = names
    profile["persona"] = [f"P{i + 1}: {name}" for i, name in enumerate(names)]
    profile["suggested_focus"] = [suggested_focus(row, overall) for _, row in profile.iterrows()]
    return profile


def build_personas(df: pd.DataFrame, k: int, seed: int = RANDOM_SEED):
    """Return (persona label for each customer, profile table). Group P1 has the highest churn."""
    raw = fit_clusters(df, k, seed)
    profile = profile_personas(df, raw)
    mapping = dict(zip(profile["cluster"], profile["persona"]))
    labels = pd.Series(raw, index=df.index).map(mapping)
    return labels, profile