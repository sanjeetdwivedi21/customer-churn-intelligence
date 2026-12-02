# syntax=docker/dockerfile:1
# Customer Churn Intelligence: dashboard image.
#   docker build -t churn-dashboard .                 -> the dashboard (default target "app")
#   docker build --target test -t churn-test .        -> same image plus pytest
#   docker run -p 8000:8000 churn-dashboard python -m uvicorn api.main:app --host 0.0.0.0 --port 8000   -> the API

# ---------- base: dependencies, code and the SQLite database ----------
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# libgomp1 is the OpenMP runtime that XGBoost needs on Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as a normal user, not root
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app:app /app

# Dependencies first, so this layer is reused until requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app . .
USER app

# Build the SQLite database from the raw CSV, so the image starts ready to use
RUN python -m src.db_setup

# ---------- test: the same image plus pytest ----------
FROM base AS test
USER root
RUN pip install pytest httpx
USER app
CMD ["python", "-m", "pytest", "-q"]

# ---------- app: the dashboard (last stage = default target) ----------
FROM base AS app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]