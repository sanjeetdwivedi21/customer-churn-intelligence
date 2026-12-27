"""Reports tab: download the current view as a PDF report and an Excel workbook."""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.campaign_tab import test_customer_ids  # noqa: E402
from src.batch_scoring import build_recommendations  # noqa: E402
from src.model_card import held_out_metrics  # noqa: E402
from src.report_builder import build_report, to_excel, to_pdf  # noqa: E402

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _build_files(filtered: pd.DataFrame, data: pd.DataFrame, metadata: dict, X_all: pd.DataFrame,
                 shap_df: pd.DataFrame, filter_text: str, levels: list, top_n: int) -> dict:
    active = filtered[filtered["churn"] == 0]
    candidates = active[active["risk_level"].isin(levels)].nlargest(top_n, "revenue_at_risk")
    grouped = shap_df.drop(columns="customer_id")
    contact = build_recommendations(data, X_all, grouped, candidates.index)

    held_out = data[data["customer_id"].isin(test_customer_ids())]
    metrics = held_out_metrics(held_out["churn"], held_out["churn_probability"], metadata["threshold"])
    report = build_report(filtered, contact, metadata, metrics, filter_text)
    return {"pdf": to_pdf(report), "xlsx": to_excel(report), "kpis": report["kpis"],
            "findings": report["findings"], "contact": contact}


def render(filtered: pd.DataFrame, data: pd.DataFrame, metadata: dict, X_all: pd.DataFrame,
           shap_df: pd.DataFrame, filter_text: str) -> None:
    st.markdown("### Download a report")
    st.caption("A PDF report and an Excel workbook for the customers selected in the sidebar: key "
               "numbers, findings, model performance on held-out customers, the contact list with "
               "rule-based suggested actions, and the assumptions and limitations. Everything in "
               "it comes from the data and the saved model, and the report says what it cannot "
               "show. Scores for customers the model trained on are slightly optimistic.")

    left, right = st.columns([2, 1])
    levels = left.multiselect("Risk levels in the contact list", ["High", "Medium"],
                              default=["High", "Medium"], key="report_levels")
    top_n = right.slider("Customers in the contact list", 10, 200, 50, step=10, key="report_n")
    signature = (filter_text, tuple(levels), top_n)
    st.caption(f"Customers in this report: {filter_text}")

    if st.button("Prepare report", key="report_prepare"):
        with st.spinner("Building the report..."):
            files = _build_files(filtered, data, metadata, X_all, shap_df, filter_text,
                                 levels, top_n)
        st.session_state["report_files"] = {"signature": signature, **files}

    ready = st.session_state.get("report_files")
    if ready is None:
        st.info("Choose the settings, then click Prepare report.")
        return
    if ready["signature"] != signature:
        st.warning("The filters or settings changed since this report was prepared. Click Prepare "
                   "report again to update it.")

    stamp = datetime.now().strftime("%Y%m%d")
    d1, d2 = st.columns(2)
    d1.download_button("Download PDF report", ready["pdf"], file_name=f"churn_report_{stamp}.pdf",
                       mime="application/pdf", key="report_pdf")
    d2.download_button("Download Excel workbook", ready["xlsx"], file_name=f"churn_report_{stamp}.xlsx",
                       mime=XLSX_MIME, key="report_xlsx")

    st.subheader("What is in the report")
    st.dataframe(ready["kpis"], hide_index=True)
    for text in ready["findings"]:
        st.write(f"- {text}")
    contact = ready["contact"]
    if contact.empty:
        st.info("No customers match the chosen risk levels, so the contact list is empty.")
    else:
        st.markdown(f"**Contact list preview** ({len(contact):,} customers in the files)")
        st.dataframe(contact[["customer_id", "risk_level", "churn_probability", "revenue_at_risk",
                              "suggested_action"]].head(10), hide_index=True)