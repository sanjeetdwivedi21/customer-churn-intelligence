"""Request and response models for the API (they also drive the interactive docs)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.api_service import MAX_BATCH

YesNo = Literal["Yes", "No"]
AddOn = Literal["Yes", "No", "No internet service"]

EXAMPLE_CUSTOMER = {
    "customerID": "EXAMPLE-0001", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5,
}


class Customer(BaseModel):
    """One customer, in the same format as the IBM Telco dataset.

    Extra fields (gender, TotalCharges, Churn) are accepted and ignored.
    """
    model_config = ConfigDict(extra="ignore", json_schema_extra={"example": EXAMPLE_CUSTOMER})

    customerID: str = Field(min_length=1, max_length=64)
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=1200, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, le=100000)


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=MAX_BATCH)


class Driver(BaseModel):
    description: str
    impact: float = Field(description="SHAP value in log-odds. Larger means a bigger push.")


class ModelPrediction(BaseModel):
    """What the statistical model says."""
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    flagged_for_retention: bool = Field(description="True when the probability reaches the decision threshold")
    expected_monthly_revenue_at_risk: float


class Recommendation(BaseModel):
    """A rule-based suggestion. It is separate from the model prediction."""
    source: str
    priority: str
    recommendation: str
    suggested_action: str
    expected_objective: str


class Prediction(BaseModel):
    customer_id: str
    model_prediction: ModelPrediction
    drivers_raising_risk: list[Driver]
    drivers_lowering_risk: list[Driver]
    recommendation: Recommendation
    notes: str


class BatchPrediction(BaseModel):
    count: int
    predictions: list[Prediction]