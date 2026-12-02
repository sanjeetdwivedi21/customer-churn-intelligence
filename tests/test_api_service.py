"""The real scoring service on the real model (needs the built project)."""
import pandas as pd
import pytest

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR, RAW_CSV_PATH

pytestmark = pytest.mark.skipif(
    not (DB_PATH.exists() and RAW_CSV_PATH.exists()
         and (MODELS_DIR / "final_model.joblib").exists()
         and (PROCESSED_DIR / "scored_customers.csv").exists()),
    reason="Build the project first (db_setup, model_tuning, explainability)")


def to_record(row: pd.Series) -> dict:
    """A dataset row as the API expects it: proper types, without the label."""
    record = row.drop(labels=["Churn", "TotalCharges"], errors="ignore").to_dict()
    record["SeniorCitizen"] = int(record["SeniorCitizen"])
    record["tenure"] = int(record["tenure"])
    record["MonthlyCharges"] = float(record["MonthlyCharges"])
    return record


@pytest.fixture(scope="module")
def service():
    from src.api_service import ChurnService
    return ChurnService.load()


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    from src.upload_validation import read_upload
    return read_upload(str(RAW_CSV_PATH))


def test_service_reproduces_the_saved_scores(service, raw):
    rows = raw.head(50)
    predictions = service.predict([to_record(row) for _, row in rows.iterrows()])
    saved = pd.read_csv(PROCESSED_DIR / "scored_customers.csv").head(50)

    assert [p["customer_id"] for p in predictions] == saved["customer_id"].tolist()
    probabilities = [p["model_prediction"]["churn_probability"] for p in predictions]
    assert probabilities == pytest.approx(saved["churn_probability"].tolist(), abs=1e-4)
    assert [p["model_prediction"]["risk_level"] for p in predictions] == saved["risk_level"].tolist()
    for p in predictions:
        assert p["recommendation"]["source"] == "Rule-based fallback"    # never an LLM call
        assert p["notes"] and "drivers_raising_risk" in p


def test_a_known_high_risk_customer(service, raw):
    row = raw[raw["customerID"] == "5150-ITWWB"].iloc[0]
    prediction = service.predict([to_record(row)])[0]
    model = prediction["model_prediction"]
    assert model["churn_probability"] == pytest.approx(0.8505, abs=5e-4)
    assert model["risk_level"] == "High" and model["flagged_for_retention"] is True
    assert model["expected_monthly_revenue_at_risk"] == pytest.approx(0.8505 * 94.85, abs=0.1)
    assert prediction["drivers_raising_risk"][0]["description"].startswith("Tenure of 3 month")


def test_invalid_input_raises_a_clear_value_error(service, raw):
    good = to_record(raw.iloc[0])
    with pytest.raises(ValueError, match="Contract"):
        service.predict([{**good, "Contract": "Weekly"}])
    with pytest.raises(ValueError, match="repeat an earlier ID"):
        service.predict([good, good])
    with pytest.raises(ValueError, match="No customers"):
        service.predict([])
    with pytest.raises(ValueError, match="At most"):
        service.predict([good] * 501)


def test_info_describes_the_saved_model(service):
    info = service.info()
    assert info["decision_threshold"] == service.metadata["threshold"]
    assert len(info["features"]) == len(service.metadata["feature_columns"])
    assert info["limitations"] and info["risk_tiers"]["medium"] < info["risk_tiers"]["high"]


def test_the_real_api_end_to_end():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.schemas import EXAMPLE_CUSTOMER

    with TestClient(create_app()) as client:           # loads the real model at startup
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/predict", json=EXAMPLE_CUSTOMER)
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["model_prediction"]["churn_probability"] <= 1
        assert body["model_prediction"]["risk_level"] in {"Low", "Medium", "High"}
        assert body["recommendation"]["source"] == "Rule-based fallback"
        assert client.post("/predict", json={**EXAMPLE_CUSTOMER, "Contract": "Weekly"}).status_code == 422