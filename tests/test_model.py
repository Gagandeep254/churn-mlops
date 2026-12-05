"""Tests for metrics, business impact, explanations and the predictor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import BusinessConfig
from src.evaluate import best_threshold_for_profit, business_impact, compute_metrics
from src.explain import original_feature_map


def test_compute_metrics_perfect_classifier() -> None:
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["f1"] == 1.0 and m["tp"] == 2 and m["fp"] == 0


def test_business_impact_math() -> None:
    biz = BusinessConfig(retention_offer_cost=10, retention_success_rate=0.5, months_retained=12)
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.2, 0.8, 0.1])  # targets customers 0 and 2
    charges = np.array([100.0, 50.0, 70.0, 30.0])
    r = business_impact(y, prob, charges, biz)
    assert r["customers_targeted"] == 2
    assert r["churners_caught"] == 1
    assert r["estimated_revenue_saved"] == pytest.approx(100 * 0.5 * 12)
    assert r["campaign_cost"] == 20
    assert r["net_savings"] == pytest.approx(580)


def test_profit_threshold_in_range(clean_df: pd.DataFrame, xgb_predictor) -> None:
    prob = xgb_predictor.predict_proba(clean_df)
    t, _ = best_threshold_for_profit(
        clean_df["Churn"].to_numpy(), prob, clean_df["MonthlyCharges"].to_numpy(), BusinessConfig()
    )
    assert 0.05 <= t <= 0.95


def test_feature_name_mapping() -> None:
    names = ["num__tenure", "cat__Contract_Two year", "cat__tenure_group_0-12m", "cat__PaymentMethod_Mailed check"]
    mapped = original_feature_map(names, ["Contract", "PaymentMethod", "tenure_group"])
    assert mapped == ["tenure", "Contract", "tenure_group", "PaymentMethod"]


@pytest.mark.parametrize("fixture", ["xgb_predictor", "lr_predictor"])
def test_predictor_outputs(request, fixture: str, clean_df: pd.DataFrame) -> None:
    predictor = request.getfixturevalue(fixture)
    results = predictor.predict(clean_df.head(5))
    assert len(results) == 5
    for r in results:
        assert 0 <= r["churn_probability"] <= 1
        assert r["risk_level"] in {"Low", "Medium", "High"}
        assert isinstance(r["top_reasons"], list)
    assert any(r["top_reasons"] for r in results)  # SHAP worked for this model type


def test_model_learns_signal(clean_df: pd.DataFrame, xgb_predictor) -> None:
    m = compute_metrics(clean_df["Churn"].to_numpy(), xgb_predictor.predict_proba(clean_df))
    assert m["roc_auc"] > 0.7


def test_risk_levels(xgb_predictor) -> None:
    assert xgb_predictor.risk_level(0.1) == "Low"
    assert xgb_predictor.risk_level(0.45) == "Medium"
    assert xgb_predictor.risk_level(0.9) == "High"
