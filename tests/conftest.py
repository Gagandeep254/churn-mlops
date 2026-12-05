"""Shared fixtures: synthetic data + a small fitted pipeline (no network, no MLflow)."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import AppConfig, load_config
from src.data_ingestion import generate_synthetic_data
from src.predict import ChurnPredictor
from src.preprocessing import clean_data
from src.train import build_pipeline


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return load_config()


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return generate_synthetic_data(n_rows=600, seed=7)


@pytest.fixture(scope="session")
def clean_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return clean_data(raw_df)


def _fit(cfg: AppConfig, df: pd.DataFrame, estimator) -> ChurnPredictor:
    X = df.drop(columns=["Churn", "customerID"])
    pipe = build_pipeline(estimator, cfg).fit(X, df["Churn"])
    return ChurnPredictor(pipe, cfg, background=X.head(50), model_version="test/v1", source="test")


@pytest.fixture(scope="session")
def xgb_predictor(cfg: AppConfig, clean_df: pd.DataFrame) -> ChurnPredictor:
    return _fit(cfg, clean_df, XGBClassifier(n_estimators=30, max_depth=3, random_state=0))


@pytest.fixture(scope="session")
def lr_predictor(cfg: AppConfig, clean_df: pd.DataFrame) -> ChurnPredictor:
    return _fit(cfg, clean_df, LogisticRegression(max_iter=1000))
