"""Customer Churn Intelligence scoring API.

Run from the project root:   python -m uvicorn api.main:app --reload
Interactive docs:            http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from api.schemas import BatchPrediction, BatchRequest, Customer, Prediction
from src.api_service import ChurnService

DESCRIPTION = (
    "Scores telecom customers with a saved churn model. Every response keeps the **model "
    "prediction** (probability, risk level, SHAP drivers) apart from the **recommendation** "
    "(rule-based). The model shows associations, not causes, and was trained on the IBM Telco "
    "dataset, so it is not guaranteed to work for other companies."
)


def create_app(service_factory=ChurnService.load) -> FastAPI:
    """Build the app. Tests pass a fake service_factory so no model is needed."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service_factory()      # load the model once, at startup
        yield

    app = FastAPI(title="Customer Churn Intelligence API", version="1.0.0",
                  description=DESCRIPTION, lifespan=lifespan)

    def score(request: Request, records: list[dict]) -> list[dict]:
        try:
            return request.app.state.service.predict(records)
        except ValueError as error:                 # invalid input (includes UploadError)
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """Send people who open the bare address to the interactive docs."""
        return RedirectResponse(url="/docs")

    @app.get("/health")
    def health(request: Request) -> dict:
        """Is the service up, and which model is loaded?"""
        return {"status": "ok", "model": request.app.state.service.info()["model_name"]}

    @app.get("/model")
    def model_info(request: Request) -> dict:
        """Model name, decision threshold, risk tiers, features, assumptions and limitations."""
        return request.app.state.service.info()

    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer, request: Request) -> dict:
        """Score one customer."""
        return score(request, [customer.model_dump()])[0]

    @app.post("/predict/batch", response_model=BatchPrediction)
    def predict_batch(batch: BatchRequest, request: Request) -> dict:
        """Score several customers at once (customer IDs must be unique)."""
        predictions = score(request, [c.model_dump() for c in batch.customers])
        return {"count": len(predictions), "predictions": predictions}

    return app


app = create_app()