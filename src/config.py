"""Typed configuration loading and logging setup.

The YAML file in ``configs/config.yaml`` is parsed into Pydantic models so that a
typo or wrong type fails fast at start-up instead of deep inside training.

Environment variable overrides (useful for Docker / CI):
    CONFIG_PATH          path to an alternative YAML file
    MLFLOW_TRACKING_URI  MLflow tracking server URI
    MODEL_SOURCE         "registry" or "local"
    MODEL_ALIAS          registry alias to serve (default "production")
    LOG_LEVEL            logging level
"""

from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


# --------------------------------------------------------------------------- #
# Config schema
# --------------------------------------------------------------------------- #
class ProjectConfig(BaseModel):
    name: str
    random_state: int = 42
    log_level: str = "INFO"


class DataConfig(BaseModel):
    url: str
    raw_path: str
    processed_path: str
    train_path: str
    test_path: str
    target: str = "Churn"
    id_column: str = "customerID"
    test_size: float = Field(0.2, gt=0, lt=1)


class FeatureConfig(BaseModel):
    numeric: list[str]
    categorical: list[str]
    engineered_numeric: list[str]
    engineered_categorical: list[str]
    tenure_bins: list[float]
    tenure_labels: list[str]
    outlier_iqr_multiplier: float = 1.5

    @property
    def all_numeric(self) -> list[str]:
        return self.numeric + self.engineered_numeric

    @property
    def all_categorical(self) -> list[str]:
        return self.categorical + self.engineered_categorical

    @property
    def raw_features(self) -> list[str]:
        """Columns a caller must supply (before feature engineering)."""
        return self.numeric + self.categorical


class TrainingConfig(BaseModel):
    models: list[Literal["logistic_regression", "random_forest", "xgboost"]]
    imbalance_strategy: Literal["class_weight", "smote"] = "class_weight"
    cv_folds: int = Field(5, ge=2)
    n_trials: int = Field(30, ge=1)
    optuna_timeout_seconds: int = 900
    optimize_metric: str = "roc_auc"
    decision_threshold: float = Field(0.5, gt=0, lt=1)
    shap_sample_size: int = 500
    background_sample_size: int = 200


class MlflowConfig(BaseModel):
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str
    registered_model_name: str
    promotion_min_roc_auc: float = 0.80


class RiskThresholds(BaseModel):
    low: float = 0.30
    high: float = 0.60


class ServingConfig(BaseModel):
    model_source: Literal["registry", "local"] = "registry"
    model_alias: str = "production"
    local_model_path: str
    local_background_path: str
    local_metadata_path: str
    risk_thresholds: RiskThresholds = RiskThresholds()
    top_k_reasons: int = 3
    max_batch_size: int = 1000


class BusinessConfig(BaseModel):
    retention_offer_cost: float = 50.0
    retention_success_rate: float = Field(0.30, ge=0, le=1)
    months_retained: int = 12


class DriftConfig(BaseModel):
    report_path: str
    summary_path: str
    drift_share_threshold: float = 0.30


class AppConfig(BaseModel):
    project: ProjectConfig
    data: DataConfig
    features: FeatureConfig
    training: TrainingConfig
    mlflow: MlflowConfig
    serving: ServingConfig
    business: BusinessConfig
    drift: DriftConfig


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths kept)."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_tracking_uri(uri: str) -> str:
    """Make relative ``sqlite:///`` / ``file:`` MLflow URIs absolute w.r.t. the project root.

    This lets ``make train`` and ``make serve`` find the same store regardless of
    the directory a command is launched from. Remote (http) URIs are unchanged.
    """
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        rel = uri.removeprefix("sqlite:///")
        if not Path(rel).is_absolute():
            return "sqlite:///" + (PROJECT_ROOT / rel).as_posix()
    if uri.startswith("file:./"):
        return (PROJECT_ROOT / uri.removeprefix("file:./")).as_uri()
    return uri


def _apply_env_overrides(raw: dict) -> dict:
    """Let deployment environments override a few keys without editing YAML."""
    if uri := os.getenv("MLFLOW_TRACKING_URI"):
        raw["mlflow"]["tracking_uri"] = uri
    if source := os.getenv("MODEL_SOURCE"):
        raw["serving"]["model_source"] = source
    if alias := os.getenv("MODEL_ALIAS"):
        raw["serving"]["model_alias"] = alias
    if level := os.getenv("LOG_LEVEL"):
        raw["project"]["log_level"] = level
    return raw


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> AppConfig:
    """Load, override and validate the YAML config (cached per path)."""
    config_path = Path(path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return AppConfig.model_validate(_apply_env_overrides(raw))


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Return a consistently formatted logger writing to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))
    return logger
