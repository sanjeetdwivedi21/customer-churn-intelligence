"""Tests for the endpoints behind the Next.js dashboard. They use the saved model outputs and
the database built from the raw CSV, but not the model itself, so they need no SHAP."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.dashboard_routes import router  # noqa: E402

app = FastAPI()
app.include_router(router)
client = TestClient(app)
ALL = {}                       # no restriction
FIGURES = {"risk_donut", "revenue_treemap", "gain_curve", "contract_churn"}


def test_meta_lists_filter_options():
    body = client.get("/dashboard/meta").json()
    assert set(body["contracts"]) == {"Month-to-month", "One year", "Two year"}
    assert body["total"] == 7043 and body["tenure_max"] == 72
    assert 0 < body["threshold"] < 1


def test_overview_full_base_matches_streamlit_numbers():
    body = client.post("/dashboard/overview", json=ALL).json()
    assert body["count"] == 7043
    assert body["kpis"]["churned"] == 1869
    assert body["kpis"]["churn_rate"] == pytest.approx(26.54, abs=0.01)
    assert body["kpis"]["pct_base"] == pytest.approx(100.0)
    assert set(body["figures"]) == FIGURES
    for fig in body["figures"].values():
        assert fig is not None and fig["data"], "every chart should be built"


def test_figures_are_plain_json_with_no_packed_arrays():
    body = client.post("/dashboard/overview", json=ALL).json()
    assert "bdata" not in str(body["figures"]), "plotly.js must be able to read the arrays"
    assert body["figures"]["risk_donut"]["layout"]["title"]["text"] == "Active customers by risk level"


def test_filters_narrow_the_base():
    filters = {"contracts": ["Month-to-month"], "internet": ["Fiber optic"], "tenure": [0, 12]}
    body = client.post("/dashboard/overview", json=filters).json()
    assert 0 < body["count"] < 7043
    assert client.post("/dashboard/customers", json=filters).json()["count"] == body["count"]


def test_empty_filter_returns_an_empty_state_not_an_error():
    body = client.post("/dashboard/overview", json={"contracts": []}).json()
    assert body == {"count": 0, "total": 7043}


def test_customers_are_ranked_highest_risk_first_and_can_be_looked_up():
    ids = client.post("/dashboard/customers", json=ALL).json()["ids"]
    assert len(ids) == 7043
    assert client.get(f"/dashboard/customers/{ids[0]}/exists").json() == {"exists": True}
    assert client.get("/dashboard/customers/NOPE/exists").json() == {"exists": False}


def test_export_is_a_csv_download():
    response = client.post("/dashboard/export", json={"tenure": [0, 5]})
    assert response.headers["content-type"].startswith("text/csv")
    assert response.text.splitlines()[0].startswith("customer_id,churn_probability")
    assert client.post("/dashboard/export", json={"contracts": []}).status_code == 404


def test_charts_follow_the_streamlit_polish_including_its_partial_failure():
    """On plotly 7.x the original show() fails part-way (itemwidth=24). We must behave the same."""
    layout = client.post("/dashboard/overview", json=ALL).json()["figures"]["risk_donut"]["layout"]
    assert layout["legend"]["orientation"] == "h" and layout["legend"]["y"] == -0.16
    assert layout["paper_bgcolor"] == "rgba(0,0,0,0)"
    donut = client.post("/dashboard/overview", json=ALL).json()["figures"]["risk_donut"]
    assert donut["data"][0]["marker"]["colors"] == ["#c44e52", "#dd8452", "#4c72b0"]


def test_full_polish_option_completes_and_restyles_traces():
    from api.figstyle import to_plotly_json
    from dashboard import charts
    from api.dashboard_data import load_data
    data, _ = load_data()
    fig = to_plotly_json(charts.risk_donut(data[data["churn"] == 0]), full=True)
    assert fig["layout"]["legend"]["itemwidth"] == 30
    assert fig["data"][0]["marker"]["line"]["color"] == "#FFFFFF"


def test_analytics_builds_every_chart_and_follows_filters():
    body = client.post("/dashboard/analytics", json=ALL).json()
    assert body["count"] == 7043 and len(body["figures"]) == 8
    assert all(fig and fig["data"] for fig in body["figures"].values())
    narrow = client.post("/dashboard/analytics", json={"contracts": ["Two year"]}).json()
    assert 0 < narrow["count"] < 7043
    assert client.post("/dashboard/analytics", json={"contracts": []}).json() == {"count": 0}


def test_subgroups_test_set_is_the_20_percent_holdout():
    body = client.post("/dashboard/subgroups", json={"pool": "test"}).json()
    gender = client.post("/dashboard/subgroups", json={"pool": "test", "grouping": body["groupings"][0]}).json()
    sizes = [int(r[1]) for r in gender["table"]["rows"]]
    assert sum(sizes) == 1409                      # 20% of 7,043
    everyone = client.post("/dashboard/subgroups", json={"pool": "all"}).json()
    assert sum(int(r[1]) for r in everyone["table"]["rows"]) == 7043


def test_subgroups_tables_and_charts_have_the_expected_shape():
    body = client.post("/dashboard/subgroups", json={"grouping": "Contract"}).json()
    names = [c["name"] for c in body["summary"]["columns"]]
    assert names[:4] == ["grouping", "highest recall", "lowest recall", "recall gap (points)"]
    assert body["summary"]["columns"][3]["align"] == "right"
    assert [c["name"] for c in body["table"]["columns"]][-1] == "ROC-AUC"
    assert set(body["figures"]) == {"recall", "calibration"}
    assert body["figures"]["recall"]["layout"]["title"]["text"].startswith("Recall by group: Contract")
    assert client.post("/dashboard/subgroups", json={"grouping": "Nope"}).status_code == 422


def test_table_cells_look_like_streamlit_dataframes():
    from api.dashboard_routes import _cell
    assert (_cell(31.0), _cell(25.1), _cell(0.8321), _cell(float("nan")), _cell(7)) == ("31", "25.1", "0.8321", "None", "7")


# ---------- customer pages ----------
def _top_customer():
    return client.post("/dashboard/customers", json=ALL).json()["ids"][0]


def test_prediction_page_has_gauge_drivers_and_strip():
    cid = _top_customer()
    body = client.get(f"/dashboard/customer/{cid}/prediction").json()
    assert body["strip"]["customer_id"] == cid and body["strip"]["risk_level"] == "High"
    assert body["facts"]["drivers_up"] and "_contrib" not in body["facts"]
    assert body["figures"]["gauge"]["data"][0]["type"] == "indicator"
    assert (body["medium"], body["high"]) == (0.27, 0.5)
    assert client.get("/dashboard/customer/NOPE/prediction").status_code == 404


def test_explain_page_builds_both_charts():
    body = client.get(f"/dashboard/customer/{_top_customer()}/explain").json()
    assert body["figures"]["global"]["data"] and body["figures"]["waterfall"]["data"]
    assert body["figures"]["waterfall"]["data"][0]["type"] == "waterfall"


def test_whatif_levers_use_the_models_integer_flags_like_the_streamlit_app():
    body = client.get(f"/dashboard/customer/{_top_customer()}/whatif").json()
    levers = {l["feature"]: l for l in body["levers"]}
    assert [l["label"] for l in body["levers"]] == ["Contract", "Payment method", "Tech support",
                                                    "Online security", "Paperless billing"]
    assert [o["value"] for o in levers["tech_support"]["options"]] == [0, 1]
    assert [o["label"] for o in levers["tech_support"]["options"]] == ["0", "1"]
    assert levers["contract"]["current"] in {o["value"] for o in levers["contract"]["options"]}


def test_whatif_a_longer_contract_and_support_lowers_risk_for_a_high_risk_customer():
    cid = _top_customer()
    levers = client.get(f"/dashboard/customer/{cid}/whatif").json()["levers"]
    current = {l["feature"]: l["current"] for l in levers}
    same = client.post(f"/dashboard/customer/{cid}/whatif", json={"values": current}).json()
    better = client.post(f"/dashboard/customer/{cid}/whatif", json={
        "values": {**current, "contract": "Two year", "tech_support": 1, "online_security": 1}}).json()
    assert better["simulated"] < same["simulated"] and better["is_drop"]
    assert better["annual_protected"] > 0 and better["delta_pct"] < 0
    assert 0 <= better["simulated"] <= 1
    assert client.post(f"/dashboard/customer/{cid}/whatif", json={"values": {"contract": "Two year"}}).status_code == 422


# ---------- campaign ----------
def test_campaign_defaults_reproduce_the_numbers_in_the_streamlit_recording():
    body = client.post("/dashboard/campaign", json={}).json()
    m = {x["label"]: x["value"] for x in body["metrics"]}
    assert m["Customers contacted"] == "566" and m["Churners reached"] == "78%"
    assert m["Customers expected to be saved"] == "73" and m["Estimated net benefit"] == "$38,221"
    assert m["Best threshold for these assumptions"] == "0.27"
    assert "above about 26%" in body["notices"][-1]["text"] and "$64.09" in body["notices"][-1]["text"]
    assert [c["name"] for c in body["strategies"]["columns"]] == [
        "strategy", "contacted", "recall", "precision", "expected_saved", "cost", "net_benefit"]


def test_campaign_roi_panel_follows_filters_and_sliders():
    full = client.post("/dashboard/campaign", json={}).json()["roi"]
    count = int(full["kpis"][0]["value"].replace(",", ""))
    assert count == 514 and len(full["priority"]["rows"]) == 50           # same 514 as Executive Overview
    assert full["kpis"][1]["value"] == f"${count * 25:,.0f}"             # default $25 offer
    cheap = client.post("/dashboard/campaign", json={"roi_offer_cost": 0}).json()["roi"]
    assert cheap["kpis"][3]["value"] == "0.0x"                            # no cost -> ROI shown as 0, as in app.py
    none = client.post("/dashboard/campaign", json={"filters": {"contracts": ["Two year"]}}).json()["roi"]
    assert "priority" not in none or none["kpis"][0]["value"] != "0"


def test_campaign_rejects_out_of_range_sliders_and_exports_csv():
    assert client.post("/dashboard/campaign", json={"offer_cost": 9999}).status_code == 422
    response = client.post("/dashboard/campaign/priority.csv", json={})
    assert response.text.splitlines()[0] == "customer_id,churn_probability,risk_level,monthly_charges,revenue_at_risk"
    assert len(response.text.splitlines()) == 51


# ---------- AI Retention Advisor ----------
import api.dashboard_advisor as advisor_mod  # noqa: E402


def test_advisor_default_plan_is_rule_based_with_scripts_and_drivers():
    cid = _top_customer()
    body = client.get(f"/dashboard/customer/{cid}/advisor").json()
    assert body["badge"] == "Rule-based fallback" and body["notice"] is None
    assert body["strip"]["customer_id"] == cid and body["strip"]["risk_level"] == "High"
    assert body["rec"]["priority"] == "High" and body["rec"]["suggested_action"]
    assert body["drivers"] and all(d["impact"] >= 0 for d in body["drivers"])
    assert body["scripts"]["email"].startswith("Subject: A loyalty offer") and cid in body["scripts"]["email"]
    assert body["scripts"]["call"].startswith(f"Call script — customer {cid}")


def test_advisor_llm_without_a_key_explains_and_falls_back(monkeypatch):
    monkeypatch.setattr(advisor_mod, "get_provider", lambda: None)
    body = client.post(f"/dashboard/customer/{_top_customer()}/advisor/llm").json()
    assert body["badge"] == "Rule-based fallback" and "missing API key" in body["notice"]


def _fake_llm(monkeypatch, behaviour):
    """Make get_provider() report a key and route use_llm=True calls through `behaviour`."""
    real = advisor_mod.generate_recommendation
    monkeypatch.setattr(advisor_mod, "get_provider", lambda: "nvidia")
    monkeypatch.setattr(advisor_mod, "guard", advisor_mod._LlmGuard(per_minute=10))
    monkeypatch.setattr(advisor_mod, "generate_recommendation",
                        lambda facts, use_llm=True: behaviour(real, facts) if use_llm else real(facts, False))


def test_advisor_llm_success_is_cached(monkeypatch):
    cid, calls = _top_customer(), []

    def behaviour(real, facts):
        calls.append(1)
        return {**real(facts, False), "suggested_action": "LLM says hi", "source": "LLM"}

    _fake_llm(monkeypatch, behaviour)
    first = client.post(f"/dashboard/customer/{cid}/advisor/llm").json()
    assert first["badge"] == "NVIDIA NIM AI" and first["rec"]["suggested_action"] == "LLM says hi"
    assert first["scripts"]["email"].count("LLM says hi") == 1
    client.post(f"/dashboard/customer/{cid}/advisor/llm")
    assert len(calls) == 1, "the second press must come from the cache, not a second paid call"


def test_advisor_llm_failures_fall_back_and_are_not_cached(monkeypatch):
    cid = _top_customer()

    def boom(real, facts):
        raise RuntimeError("network down")

    _fake_llm(monkeypatch, boom)
    failed = client.post(f"/dashboard/customer/{cid}/advisor/llm").json()
    assert failed["badge"] == "Rule-based fallback" and "failed" in failed["notice"]
    assert advisor_mod.guard.cached(cid) is None

    def silent_fallback(real, facts):               # the library's own fallback label
        return {**real(facts, False), "source": "Rule-based fallback"}

    _fake_llm(monkeypatch, silent_fallback)
    body = client.post(f"/dashboard/customer/{cid}/advisor/llm").json()
    assert "could not complete" in body["notice"] and advisor_mod.guard.cached(cid) is None


def test_advisor_llm_is_rate_limited(monkeypatch):
    monkeypatch.setattr(advisor_mod, "get_provider", lambda: "nvidia")
    monkeypatch.setattr(advisor_mod, "guard", advisor_mod._LlmGuard(per_minute=0))
    body = client.post(f"/dashboard/customer/{_top_customer()}/advisor/llm").json()
    assert "Too many AI requests" in body["notice"] and body["badge"] == "Rule-based fallback"


def test_advisor_contact_list_and_csv():
    table = client.post("/dashboard/advisor/contacts", json={"n": 20}).json()["table"]
    assert len(table["rows"]) == 20
    assert [c["name"] for c in table["columns"]][:3] == ["customer_id", "churn_probability", "risk_level"]
    assert client.post("/dashboard/advisor/contacts", json={"n": 2}).status_code == 422
    csv = client.post("/dashboard/advisor/contacts.csv", json={"n": 5}).text.splitlines()
    assert len(csv) == 6 and "main_reasons" in csv[0]
    empty = client.post("/dashboard/advisor/contacts", json={"filters": {"contracts": []}}).json()
    assert empty == {"table": None}


# ---------- Model Comparison / Model Card / Monitoring ----------
def _active_customer():
    from api.dashboard_data import load_data
    data, _ = load_data()
    return data.loc[data["churn"] == 0].sort_values("churn_probability").iloc[0]["customer_id"]


def test_comparison_defaults_and_assumption_sliders():
    body = client.post("/dashboard/comparison", json={}).json()
    assert body["missing"] is False and body["defaults"] == {"offer_cost": 50, "success_rate": 25, "horizon": 12}
    models = [r[0] for r in body["table"]["rows"]]
    assert set(models) == {"Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost"}
    assert body["notice"]["kind"] in {"success", "info"} and "**" in body["notice"]["text"]
    assert set(body["figures"]) == {"roc", "pr", "calibration", "net", "spearman", "overlap"}
    assert all(f["data"] for f in body["figures"].values()) and "bdata" not in str(body["figures"])
    costly = client.post("/dashboard/comparison", json={"offer_cost": 300, "success_rate": 5, "horizon": 3}).json()
    assert costly["notice"]["kind"] == "warning"                 # offers cost more than they save
    assert client.post("/dashboard/comparison", json={"offer_cost": 1}).status_code == 422


def test_model_card_numbers_come_from_held_out_customers():
    body = client.get("/dashboard/model-card").json()
    assert body["model_name"] == "Logistic Regression" and body["threshold"] == "0.27"
    labels = [m["label"] for m in body["performance"]]
    assert labels == ["ROC-AUC", "PR-AUC", "Recall", "Precision", "Brier score", "Customers"]
    assert body["performance"][-1]["value"] == "1,409"           # the 20% held-out set
    assert body["comparison"]["rows"] and body["drivers"]["rows"] and len(body["drivers"]["rows"]) == 5
    assert "scikit-learn" in body["trained_caption"] and "Medium from 0.27" in body["assumptions"]


def test_monitoring_experiments_empty_and_with_a_run(monkeypatch):
    import api.dashboard_model_pages as pages
    from src.experiment_log import backfill_record
    monkeypatch.setattr(pages, "load_experiments", lambda: [])
    assert client.get("/dashboard/monitoring/experiments").json() == {"empty": True}
    one = backfill_record()
    monkeypatch.setattr(pages, "load_experiments", lambda: [one])
    body = client.get("/dashboard/monitoring/experiments").json()
    assert body["empty"] is False and len(body["table"]["rows"]) == 1 and body["trend"] is None
    assert body["latest_title"].startswith("Models and settings in the latest run") and body["models"]["rows"]
    monkeypatch.setattr(pages, "load_experiments", lambda: [one, {**one, "timestamp_utc": "2099-01-01T00:00:00"}])
    assert client.get("/dashboard/monitoring/experiments").json()["trend"]["data"]


def test_drift_check_against_test_set_and_sidebar_filters():
    test = client.post("/dashboard/monitoring/drift", json={"source": "test"}).json()
    assert test["count"] == 1409 and test["kpis"][0]["value"] == "1,409"
    assert int(test["kpis"][1]["value"]) >= 1                      # most features are stable
    assert test["psi_figure"]["data"] and test["feature"] == test["features"][0] and test["prediction"]["metrics"]
    narrow = client.post("/dashboard/monitoring/drift", json={
        "source": "sidebar", "filters": {"contracts": ["Month-to-month"]}, "feature": "contract"}).json()
    assert narrow["feature"] == "contract" and int(narrow["kpis"][3]["value"]) >= 1     # a filtered group drifts
    assert narrow["prediction"]["metrics"][0]["delta"]["positive"] is True              # riskier than training
    assert client.post("/dashboard/monitoring/drift", json={"source": "sidebar", "filters": {"contracts": []}}).json() == {"empty": True}


# ---------- Survival / Personas / Reports ----------
def test_survival_for_an_active_and_a_churned_customer():
    active = _active_customer()
    body = client.post("/dashboard/survival", json={"customer_id": active, "group": "Contract", "horizon": 12}).json()
    assert body["groups"][0] == "Contract" and len(body["survival_table"]["rows"]) == 3
    assert body["customer"]["state"] == "ok" and [k["label"] for k in body["customer"]["kpis"]][1] == "Monthly charge"
    assert body["customer"]["kpis"][2]["value"].startswith("$")
    assert "Contract" not in body["customer"]["caption"] and "contract = " in body["customer"]["caption"]
    churned = client.post("/dashboard/survival", json={"customer_id": _top_customer()}).json()
    assert churned["customer"]["state"] == "churned"
    assert client.post("/dashboard/survival", json={"customer_id": "NOPE"}).status_code == 404
    assert client.post("/dashboard/survival", json={"customer_id": active, "group": "Nope"}).status_code == 422


def test_personas_groups_follow_k_and_describe_the_selected_customer():
    cid = _top_customer()
    body = client.post("/dashboard/personas", json={"customer_id": cid, "k": 5}).json()
    assert len(body["table"]["rows"]) == 5 and body["overall"] == "26.5"
    assert set(body["figures"]) == {"churn", "revenue", "bubble", "heatmap"}
    assert body["customer"]["persona"].startswith("P1") and body["customer"]["churn_rate"].endswith("%")
    assert len(client.post("/dashboard/personas", json={"customer_id": cid, "k": 3}).json()["table"]["rows"]) == 3
    assert client.get("/dashboard/personas/silhouette").json()["figure"]["data"]
    csv = client.post("/dashboard/personas/customers.csv", json={"customer_id": cid, "k": 4}).text.splitlines()
    assert csv[0] == "customer_id,persona" and len(csv) == 7044


def test_reports_prepare_builds_pdf_and_excel_with_a_preview():
    import base64
    body = client.post("/dashboard/reports/prepare", json={"top_n": 20}).json()
    assert base64.b64decode(body["pdf_b64"])[:5] == b"%PDF-" and base64.b64decode(body["xlsx_b64"])[:2] == b"PK"
    assert body["filter_text"].startswith("7,043 of 7,043 customers | contract: Month-to-month, One year, Two year")
    assert body["findings"] and body["kpis"]["rows"]
    assert body["contact"]["count"] == 20 and len(body["contact"]["table"]["rows"]) == 10
    only_high = client.post("/dashboard/reports/prepare", json={"levels": ["High"], "top_n": 10}).json()
    assert only_high["contact"]["count"] == 10
    nothing = client.post("/dashboard/reports/prepare", json={"levels": []}).json()
    assert nothing["contact"] is None                              # empty contact list, report still builds
    assert client.post("/dashboard/reports/prepare", json={"filters": {"contracts": []}}).status_code == 422


# ---------- Upload & Score ----------
import io as _io  # noqa: E402
import pandas as _pd  # noqa: E402
import api.dashboard_upload as upload_mod  # noqa: E402
from src.config import RAW_CSV_PATH as _RAW  # noqa: E402

UP = "/dashboard/upload"


def _post_csv(text_or_bytes, path=f"{UP}/score", name="customers.csv"):
    data = text_or_bytes.encode() if isinstance(text_or_bytes, str) else text_or_bytes
    return client.post(path, files={"file": (name, _io.BytesIO(data), "text/csv")})


def _telco(**changes) -> str:
    frame = _pd.read_csv(_RAW)
    for column, value in changes.items():
        frame[column] = value
    return frame.to_csv(index=False)


def test_upload_of_the_original_file_matches_the_dashboard_numbers():
    body = _post_csv(_telco()).json()
    assert body["count"] == 7043 and body["has_labels"] is True
    assert [k["value"] for k in body["kpis"]] == ["7,043", "514", "815", "$68,232"]      # same as Executive Overview
    assert [m["label"] for m in body["performance"]["metrics"]] == ["ROC-AUC", "Recall at model threshold", "Precision at model threshold"]
    assert body["figures"]["donut"]["data"] and body["figures"]["treemap"]["data"]
    assert len(body["ids"]) == 7043 and body["contacts"] == {"candidates": 1329, "max": 500, "default": 20}


def test_upload_without_a_churn_column_scores_everyone_and_skips_performance():
    frame = _pd.read_csv(_RAW).drop(columns=["Churn"]).head(300)
    body = _post_csv(frame.to_csv(index=False)).json()
    assert body["count"] == 300 and body["has_labels"] is False and body["performance"] is None


def test_upload_customer_detail_contacts_and_downloads():
    body = _post_csv(_telco()).json()
    uid, cid = body["upload_id"], body["ids"][0]
    detail = client.get(f"{UP}/{uid}/customer/{cid}").json()
    assert [m["label"] for m in detail["metrics"]] == ["Churn probability", "Risk level", "Revenue at risk"]
    assert detail["figure"]["data"][0]["type"] == "waterfall" and detail["rec"]["priority"] == "High"
    assert client.get(f"{UP}/{uid}/customer/NOPE").status_code == 404
    assert len(client.post(f"{UP}/{uid}/contacts", json={"n": 7}).json()["table"]["rows"]) == 7
    assert client.post(f"{UP}/{uid}/contacts", json={"n": 0}).status_code == 422
    assert len(client.post(f"{UP}/{uid}/contacts.csv", json={"n": 5}).text.splitlines()) == 6
    scores = client.post(f"{UP}/{uid}/scores.csv").text.splitlines()
    assert len(scores) == 7044 and scores[0].startswith("customer_id,churn_probability")


def test_upload_rejects_unusable_files_with_a_readable_message():
    frame = _pd.read_csv(_RAW)
    assert "Missing required columns" in _post_csv(frame.drop(columns=["tenure"]).to_csv(index=False)).json()["detail"]
    bad = frame.assign(Contract="Weekly").to_csv(index=False)
    response = _post_csv(bad)
    assert response.status_code == 422 and "Contract" in response.json()["detail"]
    assert _post_csv("").status_code == 422 and "empty" in _post_csv("").json()["detail"]
    assert _post_csv(b"\xff\xfe\x00\x00binary").status_code == 422
    assert _post_csv(frame.head(0).to_csv(index=False)).json()["detail"] == "The file has no rows."


def test_upload_size_and_row_limits(monkeypatch):
    monkeypatch.setattr(upload_mod, "MAX_BYTES", 1000)
    assert _post_csv(_telco()).status_code == 413
    monkeypatch.undo()
    import src.upload_validation as validation
    monkeypatch.setattr(validation, "MAX_ROWS", 100)
    response = _post_csv(_telco())
    assert response.status_code == 422 and "The limit is 100" in response.json()["detail"]


def test_sample_template_scores_and_info_lists_the_columns():
    sample = client.get(f"{UP}/sample.csv")
    assert sample.headers["content-disposition"].endswith('"sample_customers.csv"')
    assert _post_csv(sample.text).json()["count"] == 5
    info = client.get(f"{UP}/info").json()
    assert info["max_rows"] == 10000 and info["required_columns"].startswith("customerID, tenure, MonthlyCharges")


def test_upload_store_keeps_three_entries_and_expires(monkeypatch):
    small = _pd.read_csv(_RAW).head(30).to_csv(index=False)
    ids = [_post_csv(small).json()["upload_id"] for _ in range(4)]
    assert client.post(f"{UP}/{ids[0]}/scores.csv").status_code == 404           # pushed out by the 4th upload
    assert client.post(f"{UP}/{ids[3]}/scores.csv").status_code == 200
    assert "expired" in client.post(f"{UP}/{ids[0]}/scores.csv").json()["detail"]
    import time as _time
    now = _time.monotonic()
    monkeypatch.setattr(upload_mod.time, "monotonic", lambda: now + 3600)       # an hour later
    assert client.post(f"{UP}/{ids[3]}/scores.csv").status_code == 404


def test_monitoring_can_compare_an_uploaded_file_with_the_training_data():
    up = _post_csv(_telco(), path="/dashboard/monitoring/upload").json()
    assert up["count"] == 7043
    drift = client.post("/dashboard/monitoring/drift", json={"source": "upload", "upload_id": up["upload_id"]}).json()
    assert drift["count"] == 7043 and int(drift["kpis"][1]["value"]) >= 1 and drift["prediction"]["metrics"]
    assert client.post("/dashboard/monitoring/drift", json={"source": "upload"}).status_code == 422
    assert client.post("/dashboard/monitoring/drift", json={"source": "upload", "upload_id": "nope"}).status_code == 404
    assert _post_csv("a,b\n1,2", path="/dashboard/monitoring/upload").status_code == 422
