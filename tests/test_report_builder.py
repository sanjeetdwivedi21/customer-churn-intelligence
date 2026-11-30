import io
import re

import pandas as pd
import pytest
from openpyxl import load_workbook

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR
from src.report_builder import (build_report, key_findings, kpi_table, segment_table, to_excel,
                                to_pdf)

META = {"model_name": "Logistic Regression", "threshold": 0.27,
        "trained_at_utc": "2026-11-23T10:00:00+00:00",
        "assumptions": {"offer_cost": 50.0, "offer_success_rate": 0.25, "value_horizon_months": 12},
        "risk_thresholds": {"medium": 0.27, "high": 0.5}}
TEST_METRICS = {"customers": 1409, "roc_auc": 0.84, "pr_auc": 0.631, "recall": 0.778,
                "precision": 0.514, "brier": 0.139}


def customers(rows: list) -> pd.DataFrame:
    """rows: (contract, churn, risk_level, revenue_at_risk, monthly_charges)"""
    return pd.DataFrame([{
        "customer_id": f"C-{i:03d}", "contract": c, "churn": churn, "risk_level": risk,
        "revenue_at_risk": rar, "monthly_charges": bill, "churn_probability": 0.5,
        "internet_service": "DSL", "payment_method": "Mailed check", "tenure_band": "0-12 months",
    } for i, (c, churn, risk, rar, bill) in enumerate(rows)])


@pytest.fixture
def small() -> pd.DataFrame:
    return customers([
        ("Month-to-month", 1, "High", 0.0, 100), ("Month-to-month", 0, "High", 60.0, 80),
        ("Month-to-month", 0, "Low", 5.0, 50), ("Two year", 1, "Low", 0.0, 40),
        ("Two year", 0, "Medium", 15.0, 40), ("Two year", 0, "Low", 2.0, 30)])


@pytest.fixture
def big() -> pd.DataFrame:
    """60 month-to-month customers (30 churned) and 60 two-year customers (3 churned)."""
    rows = ([("Month-to-month", int(i < 30), "High", 20.0, 70) for i in range(60)]
            + [("Two year", int(i < 3), "Low", 2.0, 60) for i in range(60)])
    return customers(rows)


@pytest.fixture
def contact() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": ["C-001", "C-002"], "churn_probability": [0.74, 0.61],
        "risk_level": ["High", "High"], "monthly_charges": [111.4, 94.85],
        "revenue_at_risk": [82.73, 57.9],
        "main_reasons": ["Tenure of 11 months; Fiber optic internet service", "Pays by electronic check & more"],
        "suggested_action": ["Arrange a proactive check-in call", "Encourage automatic payment <now>"],
        "expected_objective": ["Lower churn risk", "Reduce payment friction"],
        "source": ["Rule-based fallback", "Rule-based fallback"]})


# ---------- numbers ----------

def test_kpis_by_hand(small):
    kpis = dict(kpi_table(small).itertuples(index=False, name=None))
    assert kpis["Customers in this report"] == "6"
    assert kpis["Churned customers"] == "2"
    assert kpis["Churn rate"] == "33.3%"
    assert kpis["Active customers"] == "4"
    assert kpis["High-risk active customers"] == "1"
    assert kpis["Medium-risk active customers"] == "1"
    assert kpis["Monthly revenue at risk (active)"] == "$82"          # 60 + 5 + 15 + 2
    assert kpis["Monthly revenue of churned customers"] == "$140"      # 100 + 40


def test_segment_table_by_hand(small):
    table = segment_table(small, "contract")
    first, second = table.iloc[0], table.iloc[1]
    assert first["group"] == "Month-to-month" and first["customers"] == 3 and first["churned"] == 1
    assert first["churn_rate_pct"] == pytest.approx(100 / 3)
    assert first["high_risk_active"] == 1 and first["revenue_at_risk"] == 65
    assert second["group"] == "Two year" and second["revenue_at_risk"] == 17
    assert table["churn_rate_pct"].is_monotonic_decreasing


# ---------- findings ----------

def test_findings_name_the_riskiest_and_safest_group(big):
    text = " ".join(key_findings(big))
    assert "Highest churn by contract: Month-to-month (50.0%" in text
    assert "Two year (5.0%)" in text
    assert "33 of 120 customers have churned (27.5%)" in text


def test_small_groups_are_not_named(big):
    tiny = customers([("Tiny contract", 1, "High", 10.0, 50)] * 5)
    text = " ".join(key_findings(pd.concat([big, tiny], ignore_index=True)))
    assert "Tiny contract" not in text            # 100% churn but only 5 customers


def test_single_group_gives_no_comparison(big):
    text = " ".join(key_findings(big[big["contract"] == "Two year"]))
    assert "Highest churn by contract" not in text


def test_empty_selection_is_handled():
    empty = customers([("Two year", 0, "Low", 1.0, 20)]).iloc[0:0]
    assert key_findings(empty) == ["No customers match the selected filters."]


# ---------- Excel ----------

def test_excel_workbook_structure(big, contact):
    report = build_report(big, contact, META, TEST_METRICS, "test filter")
    workbook = load_workbook(io.BytesIO(to_excel(report)))
    assert workbook.sheetnames == ["Summary", "Contact list", "Segments"]

    sheet = workbook["Contact list"]
    assert [c.value for c in sheet[1]][:3] == ["Customer ID", "Risk level", "Churn probability"]
    assert sheet.max_row == 3                                   # header + 2 customers
    assert sheet["C2"].value == pytest.approx(0.74) and sheet["C2"].number_format == "0.0%"
    assert sheet["A1"].font.name == "Arial" and sheet.freeze_panes == "A2"

    summary = [c.value for row in workbook["Summary"].iter_rows() for c in row if c.value]
    assert "Key findings" in summary and "Limitations" in summary
    assert "Model performance on held-out customers" in summary
    assert any(str(v).startswith("Customers: test filter") for v in summary)
    segments = [c.value for row in workbook["Segments"].iter_rows() for c in row if c.value]
    assert "By contract" in segments and "Month-to-month" in segments


def test_files_are_built_even_with_no_contact_list_and_no_model_metrics(big, contact):
    report = build_report(big, contact.iloc[0:0], META, None, "none")
    workbook = load_workbook(io.BytesIO(to_excel(report)))
    assert "No High or Medium" in workbook["Contact list"]["A1"].value
    assert not any(c.value == "Model performance on held-out customers"
                   for row in workbook["Summary"].iter_rows() for c in row)
    assert to_pdf(report).startswith(b"%PDF-")


# ---------- PDF ----------

def pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf))


def test_pdf_is_valid_and_survives_special_characters(big, contact):
    pdf = to_pdf(build_report(big, contact, META, TEST_METRICS, "filter with <angle> & ampersand"))
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert len(pdf) > 5000 and pages(pdf) >= 1


def test_long_contact_list_runs_over_several_pages(big, contact):
    long_contact = pd.concat([contact] * 60, ignore_index=True)          # 120 rows
    short = pages(to_pdf(build_report(big, contact, META, TEST_METRICS, "x")))
    long = pages(to_pdf(build_report(big, long_contact, META, TEST_METRICS, "x")))
    assert long > short


needs_data = pytest.mark.skipif(
    not (DB_PATH.exists() and (MODELS_DIR / "final_model.joblib").exists()
         and (PROCESSED_DIR / "scored_customers.csv").exists()
         and (PROCESSED_DIR / "shap_values.csv").exists()),
    reason="Build the project first (db_setup, model_tuning, explainability)")


@needs_data
def test_report_from_the_real_data_matches_the_dashboard_numbers():
    from src.batch_scoring import build_recommendations
    from src.data_preprocessing import load_customers, load_features
    from src.prediction import prepare_features

    scored = pd.read_csv(PROCESSED_DIR / "scored_customers.csv")
    data = load_features().merge(
        scored[["customer_id", "churn_probability", "risk_level", "revenue_at_risk"]],
        on="customer_id", validate="one_to_one")
    X = prepare_features(load_customers()).reset_index(drop=True)
    grouped = pd.read_csv(PROCESSED_DIR / "shap_values.csv").drop(columns="customer_id")
    active = data[data["churn"] == 0]
    top = active[active["risk_level"].isin(["High", "Medium"])].nlargest(25, "revenue_at_risk")
    contact = build_recommendations(data, X, grouped, top.index)

    report = build_report(data, contact, META, TEST_METRICS, "all customers")
    kpis = dict(report["kpis"].itertuples(index=False, name=None))
    assert kpis["Customers in this report"] == "7,043" and kpis["Churned customers"] == "1,869"
    assert kpis["Monthly revenue at risk (active)"] == f"${active['revenue_at_risk'].sum():,.0f}"
    text = " ".join(report["findings"])
    assert "Highest churn by contract: Month-to-month" in text
    assert len(contact) == 25 and contact["source"].eq("Rule-based fallback").all()
    assert pages(to_pdf(report)) >= 2 and len(to_excel(report)) > 5000