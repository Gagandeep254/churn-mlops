"""Streamlit demo UI for the churn model.

Two backends, chosen automatically:
  * API mode        - if the FastAPI service answers at API_URL, all scoring goes through it.
  * Standalone mode - otherwise the model is loaded directly in this process, so the app
                      also runs on its own (one command, or free hosts like Streamlit
                      Community Cloud / Hugging Face Spaces). No API keys are needed.

Run:  streamlit run app/streamlit_app.py     (optional env: API_URL, default http://localhost:8000)
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

# Make the project root importable (src/, api/) when launched as `streamlit run app/...`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_URL = os.getenv("API_URL", "http://localhost:8000")
# Sent as X-API-Key when the API is protected (API_KEY set on the server).
API_HEADERS = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}
RISK_COLORS = {"Low": "#2f855a", "Medium": "#d69e2e", "High": "#c53030"}
ADDON = ["No", "Yes", "No internet service"]
REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]  # fmt: skip

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")


class InputError(Exception):
    """Validation problems: list of (row_number, field, message)."""

    def __init__(self, problems: list[tuple[int, str, str]]) -> None:
        super().__init__(f"{len(problems)} validation error(s)")
        self.problems = problems


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
def api_health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except (requests.RequestException, ValueError):
        return None


@st.cache_resource(show_spinner="Loading model ...")
def load_local_predictor():
    """Load the model in-process (registry if available, else models/model.joblib)."""
    os.chdir(PROJECT_ROOT)  # relative paths in the config (mlflow.db, models/) resolve here
    from src.config import load_config
    from src.predict import ChurnPredictor

    return ChurnPredictor.load(load_config())


def _validate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same Pydantic rules as the API, so both modes accept/reject identical input."""
    from pydantic import ValidationError

    from api.schemas import CustomerFeatures

    clean, problems = [], []
    for i, rec in enumerate(records):
        try:
            clean.append(CustomerFeatures(**rec).model_dump())
        except ValidationError as exc:
            for err in exc.errors():
                field = err["loc"][-1] if err["loc"] else "record"
                problems.append((i, str(field), err["msg"]))
    if problems:
        raise InputError(problems)
    return clean


def _api_errors(resp: requests.Response) -> InputError:
    problems = []
    for err in resp.json().get("detail", []):
        loc = err.get("loc", [])
        row = loc[2] if len(loc) > 2 and isinstance(loc[2], int) else 0
        problems.append((row, str(loc[-1]) if loc else "record", err.get("msg", "")))
    return InputError(problems)


def score(records: list[dict[str, Any]], use_api: bool) -> list[dict[str, Any]]:
    """Score customers through the API or the in-process model."""
    if use_api:
        resp = requests.post(f"{API_URL}/predict-batch", json={"customers": records}, headers=API_HEADERS, timeout=600)
        if resp.status_code == 422:
            raise _api_errors(resp)
        resp.raise_for_status()
        return resp.json()["predictions"]
    predictor = load_local_predictor()
    return predictor.predict(pd.DataFrame(_validate(records)))


# --------------------------------------------------------------------------- #
# Sidebar: decide the mode
# --------------------------------------------------------------------------- #
health = api_health()
USE_API = bool(health and health.get("model_loaded"))

with st.sidebar:
    st.header("Service status")
    if USE_API:
        st.success(f"**API mode**\n\nModel: `{health['model_version']}`\n\nSource: {health['model_source']}")
    else:
        try:
            p = load_local_predictor()
            st.info(f"**Standalone mode** (no API needed)\n\nModel: `{p.model_version}`\n\nSource: {p.source}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"No API at {API_URL} and no local model could be loaded.\n\nRun training first.\n\n{exc}")
            st.stop()
    st.caption("Risk bands: Low < 30% ≤ Medium < 60% ≤ High")

st.title("📉 Telco Customer Churn Predictor")
single_tab, batch_tab = st.tabs(["Single customer", "Batch (CSV)"])

# --------------------------------------------------------------------------- #
# Single customer
# --------------------------------------------------------------------------- #
with single_tab:
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 4)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                   "Bank transfer (automatic)", "Credit card (automatic)"])  # fmt: skip
            paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
            monthly = st.number_input("Monthly charges ($)", 1.0, 200.0, 85.0)
        with c2:
            st.subheader("Demographics")
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
            partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
            dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
            phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
            lines = st.selectbox("Multiple lines", ["No", "Yes"]) if phone == "Yes" else "No phone service"
        with c3:
            st.subheader("Internet services")
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            addons = {}
            for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies"]:  # fmt: skip
                addons[name] = "No internet service" if internet == "No" else st.selectbox(name, ADDON[:2], key=name)
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        payload = {
            "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
            "InternetService": internet, **addons, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": round(monthly * tenure, 2),
        }  # fmt: skip
        try:
            result = score([payload], USE_API)[0]
        except InputError as exc:
            st.error("; ".join(f"{field}: {msg}" for _, field, msg in exc.problems))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
        else:
            m1, m2 = st.columns([1, 2])
            with m1:
                color = RISK_COLORS[result["risk_level"]]
                st.metric("Churn probability", f"{result['churn_probability']:.1%}")
                st.markdown(f"<h3 style='color:{color}'>{result['risk_level']} risk</h3>", unsafe_allow_html=True)
                st.progress(result["churn_probability"])
            with m2:
                st.subheader("Top reasons (SHAP)")
                if result["top_reasons"]:
                    reasons = pd.DataFrame(result["top_reasons"])
                    st.bar_chart(reasons.set_index("feature")["impact"], horizontal=True)
                    reasons["value"] = reasons["value"].astype(str)  # mixed str/int breaks Arrow
                    st.table(reasons[["feature", "value", "impact"]])
                else:
                    st.info("No features push this customer towards churn.")

# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
with batch_tab:
    st.write("Upload a CSV with the Telco columns (customerID optional, Churn ignored).")
    sample = PROJECT_ROOT / "data" / "sample_customers.csv"
    if sample.exists():
        st.download_button(
            "Download a 20-customer sample to try",
            sample.read_bytes(),
            file_name="sample_customers.csv",
            mime="text/csv",
        )
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            st.error(f"This CSV is missing required columns: {', '.join(missing)}")
            st.stop()
        if len(df) > 1000:
            st.warning(f"File has {len(df)} rows - only the first 1000 will be scored.")
        # Keep only accepted columns (unknown fields are rejected by validation).
        keep = [c for c in ["customerID", *REQUIRED_COLUMNS] if c in df.columns]
        df = df[keep].head(1000).copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "customerID" in df.columns:
            df["customerID"] = df["customerID"].astype(str)
        records = df.astype(object).where(df.notna(), None).to_dict("records")

        if st.button(f"Score {len(records)} customers", type="primary"):
            try:
                with st.spinner(f"Scoring {len(records)} customers with SHAP explanations..."):
                    predictions = score(records, USE_API)
            except InputError as exc:
                st.error(f"{len(exc.problems)} validation error(s) in the file. First few:")
                for row, field, msg in exc.problems[:5]:
                    st.write(f"- Row {row + 1}, `{field}`: {msg}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Scoring failed: {exc}")
            else:
                counts = Counter(p["risk_level"] for p in predictions)
                c1, c2, c3 = st.columns(3)
                c1.metric("🔴 High risk", counts.get("High", 0))
                c2.metric("🟡 Medium risk", counts.get("Medium", 0))
                c3.metric("🟢 Low risk", counts.get("Low", 0))
                out = pd.DataFrame(predictions)
                out["top_reasons"] = out["top_reasons"].apply(lambda r: ", ".join(x["feature"] for x in r))
                st.dataframe(out.sort_values("churn_probability", ascending=False), hide_index=True)
                st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
