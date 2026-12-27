# AI-Powered Customer Churn Intelligence System

![tests](https://github.com/sanjeetdwivedi21/customer-churn-intelligence/actions/workflows/tests.yml/badge.svg)

**Live demos**
- Web dashboard (Next.js on Vercel, with sign-in): https://customer-churn-livid.vercel.app/
- Original Streamlit dashboard: https://customer-churn-ai-analytics.streamlit.app/

> The web app talks to a FastAPI service on Render's free plan. After a quiet period the first request can take about a minute while the service wakes up.

An end-to-end project that predicts which telecom customers are likely to leave, explains why, and turns the predictions into a prioritised retention contact list. It covers SQL, exploratory analysis, machine learning, explainable AI (SHAP), retention recommendations, business simulators and an interactive Streamlit dashboard.

> The demo runs on Streamlit Community Cloud. If it has been idle it may be asleep: click "Yes, get this app back up" and wait a few seconds.

![Executive overview](docs/screenshots/01_executive.png)

## Business problem

Knowing that customers churn is not enough. The business needs to know:

- Which segments churn most
- What drives churn in the model
- Which customers to contact first
- Which retention actions to prioritise
- How much revenue is at risk, and what a campaign would be worth

This project answers those questions with data, and is explicit about what the data cannot tell us.

## Key results

All figures come from the IBM Telco Customer Churn dataset (7,043 customers, 1,869 churned, 26.5% churn rate).

**Findings from SQL and EDA**

| Finding | Value |
|---|---|
| Churn, month-to-month vs two-year contract | 42.7% vs 2.8% |
| Month-to-month customers | 55% of customers, 89% of churners |
| Churn in first 12 months vs after 4 years | 47.4% vs 9.5% |
| Churn, fiber optic vs DSL | 41.9% vs 19.0% |
| Churn, electronic check vs other payment methods | 45.3% vs 15% to 19% |
| Internet customers without vs with tech support | 41.6% vs 15.2% |
| Share of monthly revenue held by churned customers | 30.5% (higher than the 26.5% churn rate) |

**Model (held-out test set, 1,409 customers, evaluated once)**

| Metric | Value |
|---|---|
| Selected model | Logistic Regression (chosen on training data) |
| ROC-AUC / PR-AUC | 0.840 / 0.631 |
| Decision threshold | 0.27 (chosen on out-of-fold training data by estimated net benefit) |
| Recall / precision at that threshold | 0.778 / 0.514 |
| Calibration | 377 expected vs 374 actual churners |

**Estimated campaign value on the test set** (depends on the business assumptions below)

| Strategy | Net benefit |
|---|---|
| Contact nobody | $0 |
| Contact everyone | $11,195 |
| SQL rule baseline (month-to-month, 12 months or less, electronic check) | $14,818 |
| **Logistic Regression at threshold 0.27** | **$38,221** |

### Business assumptions (not from the dataset)

The dataset has no campaign data, so these are editable assumptions in `src/config.py`: offer cost $50, offer success rate 25%, and a saved customer is worth 12 months of their monthly charge. Net benefit figures change with them. The **Campaign** tab lets you change them with sliders and see the effect.

## Dashboard

Fifteen pages (chosen from the sidebar navigation), all reading saved model outputs (nothing is trained when the dashboard runs):

| Tab | What it does |
|---|---|
| Executive Overview | KPIs, risk levels, revenue at risk by segment, gain curve |
| Customer Analytics | Contract x tenure heatmap, churn by service and payment method, tenure curve |
| Churn Prediction | Probability gauge, risk level and main factors for one customer |
| Explainable AI | Global SHAP importance and a per-customer waterfall |
| AI Retention Advisor | Recommendation for a customer and a downloadable contact list |
| Upload & Score | Upload a CSV of customers in the Telco format and get scores, explanations and a report |
| What-if | Change a customer's contract, payment method or add-ons and see how the model's prediction moves |
| Campaign | Change offer cost, success rate, value horizon and threshold and see the estimated net benefit |
| Model Card | What the model is, how it was built, how well it works and where not to trust it |
| Subgroups | Recall, precision and calibration for groups such as senior citizens, contract types and tenure bands, with 95% intervals |
| Model Comparison | ROC, precision-recall, calibration and net-benefit curves for all four tuned models, and the rule that picked Logistic Regression |
| Survival & Value | Kaplan-Meier curves (how long customers stay) by contract, service and payment method, and the expected revenue of an active customer over the next months |
| Personas | KMeans groups of similar customers (clustered without looking at churn), each with its churn rate, revenue at risk and a rule-based suggested focus |
| Reports | Download a PDF report and an Excel workbook (key numbers, findings, model performance, contact list, assumptions and limitations) for the customers selected in the sidebar |
| Monitoring | The history of tuning runs (an experiment log) and a data-drift check (PSI) that compares new data with the training data |

| | |
|---|---|
| ![Analytics](docs/screenshots/02_analytics.png) | ![Explainable AI](docs/screenshots/04_explainable_ai.png) |
| Customer analytics | Explainable AI (SHAP) |
| ![Advisor](docs/screenshots/05_advisor.png) |
| Retention advisor |

### Upload & Score

The model was trained on the Telco dataset, so an uploaded CSV needs the same columns (the tab offers a sample file to download). Files are validated strictly: missing columns, unexpected values, duplicate IDs and bad numbers stop the upload with a clear message listing every problem. Up to 10,000 customers are accepted. Scoring uses the saved model, so nothing is retrained. This works for new customers in the Telco format; a dataset from another industry would need its own features and retraining.

### What-if

The what-if tab shows what the **model** predicts if a customer's setup changed, plus a ranked list of single changes. It is not a promise of what would happen in reality: the data shows associations, not causes, and monthly charges are kept fixed.

## Architecture

```
Raw CSV -> SQLite (SQL cleaning and analysis) -> Python features -> Model pipeline
        -> Saved model + threshold -> Scores + SHAP -> Recommendations -> Streamlit dashboard
```

Training code (`model_tuning.py`) and inference code (`prediction.py`) are separate. The dashboard only reads saved files. See [docs/architecture.md](docs/architecture.md).

## Project structure

```
customer-churn-intelligence/
├── .github/workflows/     CI: tests and a Docker build run on every push
├── Dockerfile, docker-compose.yml, .dockerignore
├── data/raw/              original dataset (never edited)
├── data/processed/        scored customers and SHAP values
├── sql/                   table creation, cleaning, business queries, segmentation
├── notebooks/             EDA notebook
├── src/                   config, preprocessing, features, training, tuning, evaluation,
│                          prediction, explainability, recommendations, business metrics,
│                          campaign, what-if, batch scoring, upload validation, model card,
│                          subgroups, model comparison, survival, personas, report builder
├── models/                saved pipeline, metadata, tuning results
├── reports/               model evaluation, executive summary, figures
├── dashboard/             Streamlit app and one module per tab
├── api/                   FastAPI scoring service (schemas and endpoints)
├── tests/                 pytest unit and integration tests (195)
└── docs/                  architecture and screenshots
```

## Setup

Requires Python 3.12 (3.10 to 3.12 should also work).

```powershell
git clone : https://github.com/sanjeetdwivedi21/customer-churn-intelligence.git
cd customer-churn-intelligence
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
# for development and tests: python -m pip install -r requirements-dev.txt
```

## Run the pipeline

Run from the project root, in this order:

```powershell
python -m src.db_setup               # build and validate the SQLite database
python -m src.run_queries 03_business_queries.sql
python -m src.model_training         # compare baseline models (cross-validation, training data only)
python -m src.model_tuning           # tune, choose model and threshold (several minutes)
python -m src.model_evaluation       # evaluate once on the test set, write the report
python -m src.explainability         # SHAP values, scored customers, figures
python -m src.ai_recommendations     # retention recommendations (works without an API key)
python -m src.learning_curve         # does more data help? (optional)
python -m src.experiment_log --show # history of tuning runs (every model_tuning run adds a record)
python -m pytest -q                  # 195 tests
python -m streamlit run dashboard/app.py
```

The saved model, scores and SHAP values are in the repository, so you can run the dashboard right after installing. The dashboard rebuilds the SQLite database from the raw CSV if it is missing.

The EDA lives in `notebooks/01_eda.py` (VS Code cells) and `notebooks/01_eda.ipynb`.

## Scoring API

The saved model is also available as a REST API (FastAPI), so other systems can score customers without the dashboard:

```bash
python -m uvicorn api.main:app --reload          # http://localhost:8000/docs has interactive docs
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Is the service up, and which model is loaded |
| `GET /model` | Model name, decision threshold, risk tiers, features, assumptions and limitations |
| `POST /predict` | Score one customer (same fields as the IBM Telco dataset) |
| `POST /predict/batch` | Score up to 500 customers at once (IDs must be unique) |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @docs/api_example.json
```

Each response keeps the **model prediction** (probability, risk level, expected revenue at risk, SHAP drivers) apart from the **recommendation** (rule-based, never an LLM call). Invalid input returns a 422 that names the field. The model shows associations, not causes, and was trained on one telecom dataset. With Docker: `docker compose up --build api`.

## Run with Docker (optional)

If you have Docker, you can run the dashboard without setting up Python:

```bash
docker compose up --build            # dashboard at http://localhost:8501
docker compose --profile test run --rm tests    # run the test suite inside the container
```

The image installs the pinned requirements, builds the SQLite database from the raw CSV and starts the dashboard as a non-root user. The saved model and scores are part of the repository, so it starts ready to use. To use the optional LLM recommendations, set `ANTHROPIC_API_KEY` in your shell or in a `.env` file next to `docker-compose.yml` (the `anthropic` package must also be added to the requirements). The port is bound to this computer only; edit `docker-compose.yml` to share it on your network.

## Testing and CI

195 tests cover feature engineering, business metrics, risk tiers, recommendation rules, upload validation, what-if options, the campaign simulator, the model card, subgroup metrics, model comparison, survival analysis, personas, report generation, the scoring API, drift detection, the experiment log, every dashboard page, a check that requirements.txt covers every import, and integration checks on the real database and saved artifacts (for example, uploading the original dataset must reproduce the saved scores, and the simulator must reproduce the test-set results in `reports/model_evaluation.md`). A GitHub Actions workflow builds the database and runs them on every push, and a second job builds the Docker image, runs the tests inside it and checks that the dashboard and API containers start and score a customer.

## Retention recommendations and the optional LLM

Recommendations are built only from a customer's real data and their SHAP drivers. An action appears only if the model flags the driver as raising that customer's risk **and** the customer's data matches (for example, a contract incentive only for a month-to-month customer).

- **Default:** a rule-based engine. No API key, no internet.
- **Optional:** set `NVIDIA_API_KEY` (from build.nvidia.com; no extra package needed) or `ANTHROPIC_API_KEY` in a `.env` file (copy `.env.example`). The LLM only writes the text of the recommendation from the same facts, is told not to invent anything, and never sees the customer ID. On any failure (wrong key, retired model, rate limit, unusable reply) the rule-based engine takes over and the reason is logged without the key. The dashboard's LLM checkbox is off by default, and the scoring API and the contact list always use the rules.
- Every output is labelled: `MODEL PREDICTION` is separate from `RECOMMENDATION [source]`.

API keys are read from environment variables and never stored in code. `.env` is git-ignored.

## Design decisions worth knowing

- **No leakage.** Preprocessing lives inside a scikit-learn `Pipeline`; the test set is untouched until final evaluation; the decision threshold is chosen on out-of-fold training predictions.
- **Collinear features removed.** `monthly_charges` and `total_charges` were dropped from the model after SHAP showed misleading coefficients (they duplicate internet type, add-ons and tenure). Performance did not change (test ROC-AUC 0.841 to 0.840). `monthly_charges` is still used for revenue-at-risk and business metrics.
- **No class weights.** Probabilities stay calibrated, which matters because revenue at risk is probability times monthly charge. The threshold handles the imbalance instead.
- **Simplest model wins ties.** Logistic Regression was chosen because its net benefit was within 2% of the best model, and it is the easiest to explain.
- **More data:** a learning curve on the training set (`reports/figures/18_learning_curve.png`) shows Logistic Regression has flattened at about 0.845 ROC-AUC, while Gradient Boosting is still improving slowly (0.8485 at about 4,500 rows). More rows could help boosting models a little; larger gains would likely need new features such as usage or complaint history.

## Limitations

- The data shows associations, not causes. SHAP explains what the model does, not why customers leave.
- Survival curves use Kaplan-Meier on a dataset whose churn is described as "left within the last month", which does not strictly fit a cohort design, so they are descriptive, not forecasts. Customer value is revenue, not profit, and is not discounted.
- Personas are KMeans groups on scaled numbers and one-hot categories. They depend on the number of groups chosen and are a description of the customer base, not natural types.
- Drift flags use PSI with common rule-of-thumb cut-offs (0.10 and 0.25). PSI grows with small samples, and a flag means the data differs from the training data, not that the model is wrong.
- The dataset is a snapshot. It has no usage logs, complaints or price-change history, so recommendations cannot reference them.
- Offer cost, success rate and value horizon are assumptions.
- Scores and revenue at risk on the dashboard are in-sample for the 80% of customers the model trained on, so they are slightly optimistic. The honest numbers are the test-set results above, the Model Card and `reports/model_evaluation.md`.
- The test set has 1,409 customers, so metrics carry roughly +/- 0.02 of sampling noise.
- Accuracy on other companies' customers is not guaranteed. Group-level performance is shown in the Subgroups tab, but groups in the test set are small, so many differences are within noise. It is a descriptive check, not a fairness certification.
- Do not upload real personal customer data to the public demo.

## Future improvements

- A survival model that uses each customer's own features (the Survival tab uses group-level curves)
- Uplift modelling to find customers who respond to an offer, not just those likely to leave
- An A/B test of retention actions to measure the real success rate
- Scheduled retraining, and tracking model performance once real outcomes arrive
- A PostgreSQL version of the SQL layer, and authentication and rate limiting for the API
- New data such as usage, complaints and price changes

## Data and credits

IBM Telco Customer Churn sample dataset (publicly available, for example on Kaggle). This is a learning and portfolio project, not production advice.