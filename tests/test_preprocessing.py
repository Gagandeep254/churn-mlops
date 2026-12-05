"""Unit tests for cleaning, feature engineering and the ColumnTransformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import SchemaError, validate_schema
from src.features import FeatureEngineer
from src.preprocessing import IQRClipper, build_preprocessor, clean_data


def test_total_charges_converted_to_float(clean_df: pd.DataFrame) -> None:
    assert pd.api.types.is_float_dtype(clean_df["TotalCharges"])
    assert clean_df["TotalCharges"].isna().sum() == 0


def test_blank_total_charges_filled_with_zero_for_new_customers() -> None:
    raw = pd.DataFrame({
        "customerID": ["a", "b"], "SeniorCitizen": [0, 1], "tenure": [0, 10],
        "MonthlyCharges": [50.0, 20.0], "TotalCharges": [" ", "200.5"], "Churn": ["No", "Yes"],
    })  # fmt: skip
    out = clean_data(raw)
    assert out.loc[out.customerID == "a", "TotalCharges"].item() == 0.0
    assert out.loc[out.customerID == "b", "TotalCharges"].item() == pytest.approx(200.5)


def test_duplicates_removed(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    assert raw_df.duplicated().sum() > 0
    assert clean_df.duplicated().sum() == 0
    assert clean_df["customerID"].is_unique


def test_target_is_binary_int(clean_df: pd.DataFrame) -> None:
    assert set(clean_df["Churn"].unique()) <= {0, 1}
    assert clean_df["Churn"].dtype.kind == "i"


def test_schema_validation_raises_on_missing_columns() -> None:
    with pytest.raises(SchemaError):
        validate_schema(pd.DataFrame({"tenure": [1]}))


def test_feature_engineer_adds_columns(clean_df: pd.DataFrame) -> None:
    out = FeatureEngineer().transform(clean_df)
    for col in ["tenure_group", "avg_monthly_spend", "charges_delta", "service_count", "has_auto_payment"]:
        assert col in out.columns
    assert not np.isinf(out[["avg_monthly_spend", "charges_delta"]].to_numpy()).any()


def test_feature_engineer_values() -> None:
    row = pd.DataFrame([{
        "tenure": 0, "MonthlyCharges": 80.0, "TotalCharges": 0.0, "InternetService": "Fiber optic",
        "PhoneService": "Yes", "MultipleLines": "Yes", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
        "PaymentMethod": "Credit card (automatic)",
    }])  # fmt: skip
    out = FeatureEngineer().transform(row).iloc[0]
    assert out["tenure_group"] == "0-12m"
    assert out["avg_monthly_spend"] == 80.0  # tenure 0 -> falls back to monthly bill
    assert out["charges_delta"] == 0.0
    assert out["service_count"] == 5  # phone, lines, backup, tv + internet
    assert out["has_auto_payment"] == 1.0


def test_iqr_clipper_limits_extremes() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0], [1000.0]])
    clipper = IQRClipper(k=1.5).fit(X)
    assert clipper.transform(np.array([[1e6]]))[0, 0] == pytest.approx(clipper.upper_[0])


def test_preprocessor_output_shape_and_no_nans(cfg, clean_df: pd.DataFrame) -> None:
    engineered = FeatureEngineer().transform(clean_df)
    pre = build_preprocessor(cfg.features).fit(engineered)
    out = pre.transform(engineered)
    assert out.shape[0] == len(clean_df)
    assert not np.isnan(out).any()
    assert all(n.startswith(("num__", "cat__")) for n in pre.get_feature_names_out())


def test_preprocessor_handles_unseen_category(cfg, clean_df: pd.DataFrame) -> None:
    engineered = FeatureEngineer().transform(clean_df)
    pre = build_preprocessor(cfg.features).fit(engineered)
    unseen = engineered.head(1).copy()
    unseen["PaymentMethod"] = "Crypto"
    assert pre.transform(unseen).shape[1] == len(pre.get_feature_names_out())
