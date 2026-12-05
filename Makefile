# Convenience commands. On Windows use Git Bash / WSL, or run the commands directly.
PY ?= python

.PHONY: help install data train train-fast evaluate predict serve ui mlflow-ui test lint format drift \
        docker-build docker-up docker-train docker-down clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install all dependencies (runtime + dev)
	$(PY) -m pip install -r requirements-dev.txt

data:  ## Download the Telco churn dataset into data/raw
	$(PY) -m src.data_ingestion

train:  ## Tune, compare, log to MLflow and register the best model
	$(PY) -m src.train

train-fast:  ## Quick training run (5 Optuna trials per model)
	$(PY) -m src.train --n-trials 5

evaluate:  ## Evaluate the served model + business impact
	$(PY) -m src.evaluate

predict:  ## Batch-score the test split
	$(PY) -m src.predict --input data/processed/test.csv --output reports/predictions.csv

serve:  ## Run the FastAPI service on :8000
	uvicorn api.main:app --reload --port 8000

ui:  ## Run the Streamlit demo on :8501
	streamlit run app/streamlit_app.py

mlflow-ui:  ## Browse experiments and the model registry on :5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:  ## Run unit tests with coverage
	$(PY) -m pytest --cov=src --cov=api --cov-report=term-missing

lint:  ## Static checks
	ruff check . && ruff format --check .

format:  ## Auto-format code
	ruff check --fix . && ruff format .

drift:  ## Evidently drift report (simulated drift)
	$(PY) -m src.drift --simulate

docker-build:  ## Build API and UI images
	docker compose build

docker-up:  ## Start MLflow, train inside Docker, then start API + UI
	docker compose up -d mlflow
	docker compose --profile train run --rm trainer
	docker compose up -d api ui

docker-down:  ## Stop the stack
	docker compose down

clean:  ## Remove generated artefacts (keeps raw data)
	rm -rf mlruns mlflow.db models/*.joblib models/*.csv models/*.json reports/*.json reports/*.html .pytest_cache .ruff_cache
