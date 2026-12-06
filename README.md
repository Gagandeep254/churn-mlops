# 📉 Customer Churn Prediction: End-to-End MLOps

[![CI](https://github.com/Gagandeep254/churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Gagandeep254/churn-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![MLflow](https://img.shields.io/badge/MLflow-registry-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-served-009688)
![Docker](https://img.shields.io/badge/docker-multi--stage-2496ED)

**Live demo:** https://gagandeep-churn-prediction.streamlit.app (free hosting, so the first load after a quiet spell takes about a minute)

A production-style churn prediction system for a telecom operator. It covers the full lifecycle: data cleaning and EDA, Optuna-tuned models, MLflow tracking with a Staging → Production model registry, a FastAPI service with SHAP explanations, Docker, CI/CD, drift monitoring and a Streamlit demo.

---

## 1. Problem statement

The operator loses about **26.5% of its customers**. Winning a new customer costs 5–7× more than keeping an existing one. The business needs to:

1. **Predict** which customers are likely to churn, early enough to act.
2. **Explain** why each customer is at risk, so the retention team can make the right offer.
3. **Quantify** the money a model-driven retention campaign saves.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers and 21 columns (demographics, services, account and billing data, and the `Churn` label).

---

## 2. Architecture

```mermaid
flowchart LR
    subgraph Data
        A[Raw CSV<br/>Kaggle / IBM] --> B[data_ingestion.py<br/>download + schema check]
        B --> C[preprocessing.py<br/>clean dtypes, blanks, dupes]
    end
    subgraph Training
        C --> D[train.py<br/>Optuna x 3 models<br/>5-fold CV]
        D --> E[(MLflow Tracking<br/>params / metrics / plots)]
        D --> F[(MLflow Model Registry<br/>Staging → Production)]
        D --> G[SHAP plots]
    end
    subgraph Serving
        F --> H[FastAPI<br/>/predict /predict-batch /health]
        H --> I[Streamlit UI]
        H --> J[Batch scoring<br/>predict.py]
    end
    subgraph Monitoring
        C --> K[Evidently drift report]
        K -. retrain trigger .-> D
    end
```

**Model pipeline**: one sklearn object, so training and serving can't drift apart:

```
FeatureEngineer → ColumnTransformer ┬ num: SimpleImputer → IQRClipper → StandardScaler
                                    └ cat: SimpleImputer → OneHotEncoder(handle_unknown="ignore")
                → [SMOTE, optional] → Classifier (LogReg | RandomForest | XGBoost)
```

---

## 3. Tech stack

| Layer | Tools |
|---|---|
| Data & ML | pandas, scikit-learn, XGBoost, imbalanced-learn, Optuna |
| Explainability | SHAP (TreeExplainer / LinearExplainer) |
| Experiment tracking & registry | MLflow (SQLite backend locally, tracking server in Docker) |
| Serving | FastAPI, Pydantic v2, Uvicorn |
| UI | Streamlit |
| Monitoring | Evidently (data drift) |
| Packaging & CI/CD | Docker (multi-stage, non-root), docker-compose, GitHub Actions, Ruff, pytest |
| Config | YAML validated by Pydantic, env-var overrides |

---

## 4. Project structure

```
churn-mlops/
├── api/                  FastAPI app (main.py) + Pydantic schemas (schemas.py)
├── app/                  Streamlit demo UI + its Dockerfile
├── configs/config.yaml   all paths, features, hyper-params, thresholds, business assumptions
├── data/                 raw/ + processed/ (git-ignored)
├── notebooks/01_eda.ipynb
├── reports/              figures, model comparison, metrics, drift report
├── src/
│   ├── config.py         typed config + logging
│   ├── data_ingestion.py download, schema validation, synthetic generator for CI
│   ├── preprocessing.py  cleaning + ColumnTransformer + IQRClipper
│   ├── features.py       FeatureEngineer transformer
│   ├── train.py          Optuna tuning, MLflow logging, registry promotion
│   ├── evaluate.py       metrics, plots, business impact, profit-optimal threshold
│   ├── explain.py        SHAP helpers (one-hot aggregation, top reasons)
│   ├── predict.py        ChurnPredictor (registry/local loading) + batch CLI
│   └── drift.py          Evidently drift check
├── tests/                preprocessing, model and API tests (31 tests)
├── setup.bat, start.bat, run_app.bat   one-click Windows setup / launch
├── Dockerfile, docker-compose.yml, Makefile, requirements*.txt, pyproject.toml
└── .github/workflows/ci.yml
```

---

## 5. Data cleaning & EDA highlights

| Issue | Fix |
|---|---|
| `TotalCharges` stored as **text** | `pd.to_numeric` |
| 11 blank `TotalCharges` (all `tenure = 0`) | filled with `tenure × MonthlyCharges` = 0, since these customers haven't been billed yet (rows not dropped) |
| Duplicates | exact rows and repeated `customerID` removed (none in the original file; handled for future extracts) |
| Outliers | none by the IQR rule; an `IQRClipper` inside the pipeline guards the API against bad inputs |
| Class imbalance (26.5%) | `class_weight="balanced"` / `scale_pos_weight` (or SMOTE via config) |

**Key insights** (full analysis in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)):

| Segment | Churn rate |
|---|---|
| Month-to-month vs one-year vs two-year contract | **42.7%** vs 11.3% vs 2.8% |
| Tenure 0–12 months vs 61+ months | **47.4%** vs 6.6% |
| Fiber optic vs DSL | **41.9%** vs 19.0% |
| Electronic check vs automatic payments | **45.3%** vs 15–17% |
| No TechSupport vs with TechSupport | **41.6%** vs 15.2% |

**Engineered features:** `tenure_group`, `avg_monthly_spend` (TotalCharges / tenure), `charges_delta` (current bill minus historical average, which captures price increases), `service_count`, `has_auto_payment`.

---

## 6. Results

Held-out test set: **1,409 customers** (stratified 20% split). Every model was tuned with **20 Optuna trials × 5-fold stratified CV**, using class weighting for the imbalance. Decision threshold = 0.5.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| **Random Forest** (selected) | **0.848** | 0.843 | 0.654 | **0.530** | 0.783 | **0.632** | **0.758** |
| XGBoost | 0.848 | **0.845** | **0.661** | 0.515 | **0.794** | 0.625 | 0.747 |
| Logistic Regression | 0.846 | 0.841 | 0.633 | 0.499 | 0.791 | 0.612 | 0.734 |

Confusion matrix (Random Forest): **TP 293 · FN 81 · FP 260 · TN 775**. The model **catches 78% of churners**.

> All three models land within 0.005 ROC-AUC of each other. This dataset is largely linearly separable, so the feature engineering and the imbalance handling matter more than the choice of algorithm. Selection uses the **CV** score to avoid tuning on the test set.

| Model comparison | SHAP global importance |
|---|---|
| ![comparison](reports/figures/model_comparison.png) | ![shap importance](reports/figures/shap_importance.png) |

| SHAP summary (beeswarm) | ROC & PR curves (Random Forest) |
|---|---|
| ![shap summary](reports/figures/shap_summary.png) | ![roc pr](reports/figures/random_forest/roc_pr.png) |

**SHAP force plot**: the highest-risk test customer (p = 0.93) is driven by a month-to-month contract, 1-month tenure, fiber optic and no TechSupport/OnlineSecurity:

![force plot](reports/figures/shap_force_high_risk.png)

---

## 7. MLflow: tracking & registry

* Each training run creates a **parent run** with one **nested run per model**. Every nested run logs its Optuna best parameters, CV and test metrics, business KPIs, the confusion matrix, ROC/PR curves, the Optuna trial history and the serialized pipeline (with signature + input example).
* The best model (chosen by **CV** score, so the test set stays unbiased) is **registered** as `telco-churn-classifier`. It moves to **Staging** first and is then promoted to **Production** (stage + `@production` alias) **only if** it passes a quality gate (test ROC-AUC ≥ 0.80) **and** beats the current champion.
* The API loads `models:/telco-churn-classifier@production`. If the registry can't be reached, it falls back to a local copy.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # http://localhost:5000
```

---

## 8. API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | status, whether the model is loaded, model version and source |
| POST | `/predict` | one customer → probability, label, risk level, top 3 SHAP reasons |
| POST | `/predict-batch` | up to 1,000 customers + risk summary |

Validation: strict enums for all categorical fields, numeric range checks, cross-field business rules (e.g. internet add-ons must be `"No internet service"` when `InternetService="No"`), and extra fields are rejected (HTTP 422).

Real response from the running service (model loaded from the MLflow registry):

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @customer.json
```

```json
{
  "customer_id": "7590-VHVEG",
  "churn_probability": 0.8924,
  "churn_prediction": true,
  "risk_level": "High",
  "top_reasons": [
    {"feature": "Contract", "value": "Month-to-month", "impact": 0.0753,
     "description": "Contract = Month-to-month increases churn risk"},
    {"feature": "InternetService", "value": "Fiber optic", "impact": 0.0535,
     "description": "InternetService = Fiber optic increases churn risk"},
    {"feature": "tenure", "value": 2, "impact": 0.0463,
     "description": "tenure = 2 increases churn risk"}
  ]
}
```

`GET /health` → `{"status":"ok","model_loaded":true,"model_version":"telco-churn-classifier/v1","model_source":"mlflow-registry"}`

Risk levels: **Low** p < 0.30 · **Medium** 0.30–0.60 · **High** ≥ 0.60. On the test set, the actual churn rate is **58%** for High, 26% for Medium and **6%** for Low, so the bands are well separated.

---

## 9. How to run

### Quick start on Windows (double-click)

1. **`setup.bat`**: creates `.venv`, installs everything, downloads the data and trains a model if none exists (first run takes 5–10 minutes).
2. **`start.bat`**: opens the API, Streamlit UI and MLflow in three windows and launches them in your browser.

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Close the three console windows to stop everything.

### Option A: Local, manual (Windows / macOS / Linux)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.data_ingestion          # 1. download data → data/raw/
python -m src.train                   # 2. tune + track + register (add --n-trials 5 for a fast run)
pytest                                # 3. tests

uvicorn api.main:app --port 8000      # 4. API     → http://localhost:8000/docs
streamlit run app/streamlit_app.py    # 5. UI      → http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # 6. MLflow → http://localhost:5000
```

Extras:

```bash
python -m src.evaluate                # metrics + business impact → reports/evaluation.json
python -m src.drift --simulate        # Evidently report → reports/drift_report.html
python -m src.predict --input data/processed/test.csv --output reports/predictions.csv
```

With `make` (Linux/macOS/Git Bash): `make install data train test serve ui mlflow-ui drift`.

### Standalone app (no API, no keys)

The Streamlit app detects whether the API is running. If it isn't, the app loads the model **in-process** (*standalone mode*), so a single command is enough:

```bash
streamlit run app/streamlit_app.py      # or double-click run_app.bat on Windows
```

No API keys or paid services are used anywhere in this project.

### Free online hosting (public link)

The trained model (`models/model.joblib`, ~9.5 MB) is committed, so the app runs online without retraining:

* **Streamlit Community Cloud** (free): push the repo to GitHub → [share.streamlit.io](https://share.streamlit.io) → *New app* → choose the repo, main file `app/streamlit_app.py` → Deploy. It installs `app/requirements.txt` and starts in standalone mode. The live demo above runs exactly like this, on Python 3.12 (newer Python versions don't have wheels for every dependency yet).
* **Hugging Face Spaces** (free): create a *Docker* Space and push this repo (the root `Dockerfile` serves the API).

Free tiers sleep when idle and wake up on the next visit (first load ~30–60 s).

### Option B: Docker

```bash
docker compose up -d mlflow                        # tracking server + registry on :5000
docker compose --profile train run --rm trainer    # train + register inside the stack
docker compose up -d api ui                        # API :8000, Streamlit :8501
```

The API image is multi-stage (build tools stay in the builder stage), runs as a **non-root** user and includes a `HEALTHCHECK`.

### Download the data manually (optional)

`python -m src.data_ingestion` downloads the file automatically. To get it by hand, download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and save it as `data/raw/telco_churn.csv`.

---

## 10. CI/CD

`.github/workflows/ci.yml` runs on every push and PR:

1. **Lint**: `ruff check` + `ruff format --check`
2. **Test**: pytest with coverage, plus an end-to-end **training smoke test** on synthetic data (no network needed)
3. **Docker**: builds the API and UI images, then smoke-tests `/health` inside the container

---

## 11. Monitoring: data drift

`src/drift.py` compares the training (reference) data with new data using Evidently's `DataDriftPreset`. It writes an HTML report and a JSON summary, and raises an alert when more than 20% of the columns drift. `--simulate` injects a realistic shift (a 25% price increase and more month-to-month / fiber customers) for demos.

| Scenario | Drifted columns | Result |
|---|---|---|
| Train vs. test split | 0 / 19 | ✅ OK |
| Simulated drift (`--simulate`) | 5 / 19 (26%) | 🚨 ALERT: retrain recommended |

---

## 12. Business recommendations

**Assumptions** (all in `configs/config.yaml`): a retention offer costs **$50** per targeted customer, **30%** of contacted churners are retained, and a retained customer is worth **12 months** of their bill.

**Impact on the 1,409-customer test set** (Random Forest, threshold 0.5):

| KPI | Value |
|---|---|
| Customers targeted | 553 |
| Churners caught | 293 of 374 (**78%**) |
| Annual revenue at risk from churners | $326,579 |
| Estimated revenue saved | **$78,321** |
| Campaign cost | $27,650 |
| **Net savings** | **$50,671 (ROI 1.83×)** |
| Profit-optimal threshold (from `evaluate.py`) | 0.41 → **$52,603** net |

Scaled to the full 7,043-customer base (5× the test set), that is roughly **$250K+ net savings per year**.

**Who the High-risk customers are** (421 test customers, 58% actually churned): 100% are on month-to-month contracts, 89% have no TechSupport, 80% have fiber optic, 65% pay by electronic check, and 64% are in their first year. Together they bill **$32K per month**.

**Retention strategies by driver:**

| Driver (SHAP + EDA) | Recommended action |
|---|---|
| Month-to-month contract | Offer a 10–15% discount for switching to a 1- or 2-year contract (2-year churn is only 2.8%) |
| First 12 months | Structured onboarding: welcome call, a check-in at day 30/60/90, and first-bill review |
| Fiber optic | Investigate price and service quality; proactive speed and outage credits; loyalty pricing |
| Electronic check | A $5/month incentive for switching to auto-pay (auto-pay churn is about 15% vs 45%) |
| No TechSupport / OnlineSecurity | Free 3-month trial of these add-ons for High-risk customers |
| Price increases (`charges_delta`) | Flag bill increases above 15% for a retention call before the bill lands |

**Operating model:** score all customers weekly through `/predict-batch`. Give **High** risk customers a proactive call with a personalised offer based on their top SHAP reasons, give **Medium** risk customers an automated email/SMS offer, and leave **Low** risk customers alone (no spend).

---

## 13. Screenshots

**Streamlit demo**: one customer scored with the churn probability, risk level and SHAP reasons:

![Streamlit demo](docs/images/streamlit.png)

| FastAPI (Swagger UI) | MLflow Model Registry |
|---|---|
| ![Swagger UI](docs/images/swagger.png) | ![MLflow registry](docs/images/mlflow.png) |

The model plots in `reports/figures/` are generated automatically by training.

---

## 14. Future improvements

* **Automated retraining**: trigger `src.train` (Airflow / Prefect / GitHub Actions cron) when drift is detected, with champion/challenger evaluation already built in.
* **Prediction logging & monitoring**: store requests and scores, track **prediction and concept drift** once true labels arrive, with Prometheus + Grafana dashboards.
* **Uplift modeling**: target customers who are *persuadable* by an offer, not just those likely to churn.
* **Survival analysis** (Cox / DeepSurv) to predict *when* a customer will churn.
* **Cloud deployment**: push images to a registry and deploy on ECS/Cloud Run/Kubernetes; use S3/GCS for MLflow artifacts and Postgres for the backend.
* **Feature store** (Feast) and **data validation** (Great Expectations / Pandera) at ingestion.
* **Probability calibration** and per-segment fairness checks.
* **A/B testing** the retention campaign to measure real (not estimated) savings.

---

## License

[MIT](LICENSE). The dataset belongs to IBM and is used here for educational purposes.
