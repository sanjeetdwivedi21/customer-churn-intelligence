"""Personas tab: groups of similar customers, with their churn, revenue at risk and suggested focus."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.personas import REQUIRED_COLUMNS, build_personas, silhouette_by_k  # noqa: E402

SHARE_COLUMNS = {
    "share_month_to_month": "Month-to-month", "share_fiber": "Fiber optic",
    "share_electronic_check": "Electronic check", "share_senior": "Senior citizen",
    "share_partner": "Has partner", "share_dependents": "Has dependents",
    "share_tech_support": "Has tech support",
}


@st.cache_data(show_spinner="Finding customer groups...")
def cached_personas(frame: pd.DataFrame, k: int):
    return build_personas(frame, k)


@st.cache_data(show_spinner="Comparing group counts...")
def cached_silhouette(frame: pd.DataFrame) -> pd.DataFrame:
    return silhouette_by_k(frame, range(3, 9))


def _show(fig, key: str) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def _style(fig, title: str, height: int = 380):
    fig.update_layout(template="plotly_white", title=title, height=height,
                      margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return fig


def render(data: pd.DataFrame, customer_id: str) -> None:
    st.markdown("### Customer personas")
    st.caption("Groups of similar customers found by KMeans on customer attributes (tenure, bill, "
               "contract, services, payment method, household). The clustering never sees churn: "
               "churn rate and revenue at risk are measured afterwards for each group. Names are "
               "generated from each group's average profile. Personas depend on the number of "
               "groups and on the method, so treat them as a way to describe the customer base, "
               "not as natural types. Revenue at risk uses in-sample model scores for active "
               "customers, so it is slightly optimistic.")

    frame = data[REQUIRED_COLUMNS]
    k = st.slider("Number of groups", 3, 8, 5, key="persona_k")
    labels, profile = cached_personas(frame, k)
    overall = 100 * float(frame["churn"].mean())

    with st.expander("How many groups? (silhouette score)"):
        scores = cached_silhouette(frame)
        fig = px.bar(scores, x="k", y="silhouette", text_auto=".2f",
                     color_discrete_sequence=["#4c72b0"],
                     labels={"k": "Number of groups", "silhouette": "Silhouette score"})
        _show(_style(fig, "Silhouette score by number of groups", 300), "persona_silhouette")
        st.caption("Higher means better-separated groups; values near 0 mean groups overlap. Mixed "
                   "numeric and category data usually gives modest scores, so use this as a guide, "
                   "not a verdict. Pick the count that gives groups you can describe and act on.")

    st.subheader("The groups")
    table = pd.DataFrame({
        "persona": profile["persona"],
        "customers": profile["customers"],
        "share (%)": profile["share_pct"].round(1),
        "churn rate (%)": profile["churn_rate_pct"].round(1),
        "avg tenure (months)": profile["avg_tenure"].round(1),
        "avg bill ($)": profile["avg_monthly_charge"].round(2),
        "active customers": profile["active_customers"],
        "high-risk active": profile["high_risk_active"],
        "revenue at risk ($/month)": profile["revenue_at_risk"].round(0),
        "suggested focus (rule-based)": profile["suggested_focus"],
    })
    st.dataframe(table, hide_index=True)
    st.caption(f"Overall churn rate: {overall:.1f}%. Groups are numbered by churn rate, highest first. "
               "Suggested focus comes from simple rules on the group's profile (the same ideas as the "
               "Retention Advisor). They are starting points to test, not proven actions.")

    left, right = st.columns(2)
    with left:
        fig = px.bar(profile, x="persona", y="churn_rate_pct", color="churn_rate_pct",
                     color_continuous_scale="Reds", text_auto=".1f",
                     labels={"churn_rate_pct": "Churn rate (%)", "persona": ""})
        fig.add_hline(y=overall, line_dash="dash", line_color="#9ca3af",
                      annotation_text="overall", annotation_position="top right")
        fig.update_layout(coloraxis_showscale=False)
        _show(_style(fig, "Churn rate by persona"), "persona_churn")
    with right:
        fig = px.bar(profile, x="persona", y="revenue_at_risk", text_auto="$,.0f",
                     color_discrete_sequence=["#1f2a44"],
                     labels={"revenue_at_risk": "Revenue at risk ($/month)", "persona": ""})
        _show(_style(fig, "Monthly revenue at risk by persona (active customers)"), "persona_revenue")

    fig = px.scatter(profile, x="avg_tenure", y="churn_rate_pct", size="customers", color="persona",
                     labels={"avg_tenure": "Average tenure (months)", "churn_rate_pct": "Churn rate (%)"},
                     size_max=60)
    _show(_style(fig, "Tenure vs churn rate (bubble size = customers)", 420), "persona_bubble")

    shares = (profile.set_index("persona")[list(SHARE_COLUMNS)] * 100).rename(columns=SHARE_COLUMNS)
    fig = px.imshow(shares, text_auto=".0f", aspect="auto", color_continuous_scale="Blues",
                    labels={"color": "% of group"})
    _show(_style(fig, "What each group looks like (% of the group with each trait)", 340),
          "persona_heatmap")

    st.subheader(f"Selected customer: {customer_id}")
    mine = labels[data["customer_id"] == customer_id]
    if mine.empty:
        st.info("Customer not found.")
    else:
        row = profile[profile["persona"] == mine.iloc[0]].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.markdown("<div style='font-size:.85rem;color:#6b7280'>Persona</div>"
                    f"<div style='font-size:1.15rem;font-weight:600'>{mine.iloc[0]}</div>",
                    unsafe_allow_html=True)
        c2.metric("Group churn rate", f"{row['churn_rate_pct']:.1f}%")
        c3.metric("Group size", f"{int(row['customers']):,}")
        st.caption(f"Suggested focus for this group (rule-based): {row['suggested_focus']}")

    st.download_button("Download customers with their persona (CSV)",
                       data[["customer_id"]].assign(persona=labels.to_numpy()).to_csv(index=False),
                       file_name="customer_personas.csv", mime="text/csv")