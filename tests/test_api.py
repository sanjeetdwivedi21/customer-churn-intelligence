"""API tests with a fake service, so they need no model, database or SHAP."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from api.schemas import EXAMPLE_CUSTOMER  # noqa: E402


class FakeService:
    def info(self) -> dict:
        return {"model_name": "Fake model", "decision_threshold": 0.27,
                "risk_tiers": {"medium": 0.27, "high": 0.5}, "trained_at_utc": "2026-01-01",
                "features": ["tenure_months"], "business_assumptions": {}, "limitations": ["x"]}

    def predict(self, records: list[dict]) -> list[dict]:
        if any(r["customerID"] == "BAD" for r in records):
            raise ValueError("Contract: 1 row with unexpected values ['Weekly']")
        return [{
            "customer_id": r["customerID"],
            "model_prediction": {"churn_probability": 0.8, "risk_level": "High",
                                 "flagged_for_retention": True,
                                 "expected_monthly_revenue_at_risk": 76.4},
            "drivers_raising_risk": [{"description": "Tenure of 3 months", "impact": 0.94}],
            "drivers_lowering_risk": [],
            "recommendation": {"source": "Rule-based fallback", "priority": "High",
                               "recommendation": "Call the customer", "suggested_action": "Call",
                               "expected_objective": "Keep the customer"},
            "notes": "test",
        } for r in records]


@pytest.fixture
def client():
    with TestClient(create_app(service_factory=FakeService)) as test_client:
        yield test_client


def customer(**overrides) -> dict:
    return {**EXAMPLE_CUSTOMER, **overrides}


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model": "Fake model"}
    info = client.get("/model").json()
    assert info["decision_threshold"] == 0.27 and info["limitations"]


def test_predict_keeps_the_model_prediction_apart_from_the_recommendation(client):
    response = client.post("/predict", json=customer())
    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "EXAMPLE-0001"
    assert body["model_prediction"]["risk_level"] == "High"
    assert body["recommendation"]["source"] == "Rule-based fallback"
    assert body["drivers_raising_risk"][0]["description"] == "Tenure of 3 months"


def test_missing_field_is_rejected(client):
    payload = customer()
    del payload["Contract"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert any(error["loc"][-1] == "Contract" for error in response.json()["detail"])


@pytest.mark.parametrize("field, value", [
    ("Contract", "Weekly"), ("InternetService", "Satellite"), ("SeniorCitizen", 2),
    ("tenure", -1), ("MonthlyCharges", -5), ("Partner", "Maybe"), ("customerID", ""),
])
def test_invalid_values_are_rejected_and_the_field_is_named(client, field, value):
    response = client.post("/predict", json=customer(**{field: value}))
    assert response.status_code == 422
    assert any(error["loc"][-1] == field for error in response.json()["detail"])


def test_extra_fields_are_ignored(client):
    payload = customer(gender="Female", TotalCharges="286.85", Churn="Yes")
    assert client.post("/predict", json=payload).status_code == 200


def test_batch_scores_every_customer(client):
    batch = {"customers": [customer(customerID="A"), customer(customerID="B")]}
    body = client.post("/predict/batch", json=batch).json()
    assert body["count"] == 2
    assert [p["customer_id"] for p in body["predictions"]] == ["A", "B"]


def test_empty_and_oversized_batches_are_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
    too_many = {"customers": [customer(customerID=f"C{i}") for i in range(501)]}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_a_value_error_from_the_service_becomes_a_422_with_its_message(client):
    response = client.post("/predict", json=customer(customerID="BAD"))
    assert response.status_code == 422
    assert "unexpected values" in response.json()["detail"]


def test_openapi_lists_the_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model", "/predict", "/predict/batch"} <= set(paths)


def test_the_bare_address_redirects_to_the_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"