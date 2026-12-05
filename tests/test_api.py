"""API tests using FastAPI's TestClient with an in-memory model (no MLflow needed)."""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import EXAMPLE_CUSTOMER


@pytest.fixture()
def client(xgb_predictor):
    # Not using `with TestClient(...)` skips the lifespan, so we inject the model.
    app.state.predictor = xgb_predictor
    yield TestClient(app)
    app.state.predictor = None


def test_health_ok(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test/v1"


def test_health_degraded_and_predict_503_without_model() -> None:
    app.state.predictor = None
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "degraded"
    assert c.post("/predict", json=EXAMPLE_CUSTOMER).status_code == 503


def test_predict_single(client: TestClient) -> None:
    resp = client.post("/predict", json=EXAMPLE_CUSTOMER)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["customer_id"] == EXAMPLE_CUSTOMER["customerID"]
    assert len(body["top_reasons"]) <= 3
    for reason in body["top_reasons"]:
        assert reason["impact"] > 0


def test_total_charges_optional(client: TestClient) -> None:
    payload = {k: v for k, v in EXAMPLE_CUSTOMER.items() if k != "TotalCharges"}
    assert client.post("/predict", json=payload).status_code == 200


def test_predict_batch(client: TestClient) -> None:
    low_risk = copy.deepcopy(EXAMPLE_CUSTOMER) | {
        "customerID": "LOW-1", "tenure": 70, "Contract": "Two year",
        "PaymentMethod": "Bank transfer (automatic)", "TotalCharges": 6000.0,
    }  # fmt: skip
    resp = client.post("/predict-batch", json={"customers": [EXAMPLE_CUSTOMER, low_risk]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["n_customers"] == 2
    assert sum(body["risk_summary"].values()) == 2
    assert [p["customer_id"] for p in body["predictions"]] == ["7590-VHVEG", "LOW-1"]


@pytest.mark.parametrize(
    "override",
    [
        {"Contract": "Weekly"},  # unknown category
        {"tenure": -1},  # out of range
        {"MonthlyCharges": 0},  # must be > 0
        {"PhoneService": "No"},  # inconsistent with MultipleLines="No"
        {"unexpected_field": 1},  # extra fields forbidden
    ],
)
def test_validation_errors(client: TestClient, override: dict) -> None:
    assert client.post("/predict", json=EXAMPLE_CUSTOMER | override).status_code == 422


def test_empty_batch_rejected(client: TestClient) -> None:
    assert client.post("/predict-batch", json={"customers": []}).status_code == 422


def test_api_key_enforced_when_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/predict", json=EXAMPLE_CUSTOMER).status_code == 401
    assert client.post("/predict", json=EXAMPLE_CUSTOMER, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=EXAMPLE_CUSTOMER, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays open for probes


def test_api_open_when_no_key_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY", raising=False)
    assert client.post("/predict", json=EXAMPLE_CUSTOMER).status_code == 200
