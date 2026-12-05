"""SHAP explainability helpers shared by training (plots) and serving (top reasons).

The fitted pipeline is ``features -> preprocessor -> [smote] -> model``. SHAP is
computed on the *model* using the preprocessed matrix, then one-hot columns are
aggregated back to the original business feature (e.g. all ``Contract_*``
columns -> ``Contract``) so explanations are readable by non-technical users.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from src.config import get_logger

logger = get_logger(__name__)

TREE_MODEL_HINTS = ("Forest", "XGB", "GradientBoosting", "LGBM", "Tree")


@dataclass
class TransformedData:
    engineered: pd.DataFrame  # raw + engineered columns (human-readable values)
    matrix: np.ndarray  # model-ready numeric matrix
    feature_names: list[str]  # column names of ``matrix``


def transform_for_model(pipeline, X: pd.DataFrame) -> TransformedData:
    """Run X through every step except the estimator (samplers are skipped)."""
    engineered = pipeline.named_steps["features"].transform(X)
    preprocessor = pipeline.named_steps["preprocessor"]
    matrix = np.asarray(preprocessor.transform(engineered), dtype=float)
    return TransformedData(engineered, matrix, list(preprocessor.get_feature_names_out()))


def original_feature_map(feature_names: list[str], categorical: list[str]) -> list[str]:
    """Map ColumnTransformer output names back to the source column.

    ``num__tenure`` -> ``tenure``; ``cat__Contract_Two year`` -> ``Contract``.
    """
    cats_by_len = sorted(categorical, key=len, reverse=True)  # longest match first
    mapped: list[str] = []
    for name in feature_names:
        prefix, _, rest = name.partition("__")
        if prefix == "cat":
            mapped.append(next((c for c in cats_by_len if rest.startswith(f"{c}_")), rest))
        else:
            mapped.append(rest)
    return mapped


def is_tree_model(model) -> bool:
    return any(hint in type(model).__name__ for hint in TREE_MODEL_HINTS)


def build_explainer(model, background: np.ndarray | None = None):
    """TreeExplainer for tree ensembles, LinearExplainer for linear models."""
    if is_tree_model(model):
        return shap.TreeExplainer(model)
    if background is None:
        raise ValueError("Linear models need a background sample for SHAP")
    return shap.LinearExplainer(model, shap.maskers.Independent(background, max_samples=100))


def positive_class_shap(explainer, matrix: np.ndarray, approximate: bool = False) -> np.ndarray:
    """Return SHAP values for the churn (=1) class as shape (n_samples, n_features).

    ``approximate=True`` uses the fast Saabas approximation for tree models
    (about 10-50x faster); used for large batches where latency matters more than exactness.
    """
    if approximate and isinstance(explainer, shap.TreeExplainer):
        values = explainer.shap_values(matrix, approximate=True)
    else:
        values = explainer.shap_values(matrix)
    if isinstance(values, list):  # older SHAP: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # newer SHAP: (n, features, classes)
        values = values[:, :, 1]
    return values


def aggregate_by_original(shap_values: np.ndarray, feature_names: list[str], categorical: list[str]) -> pd.DataFrame:
    """Sum one-hot SHAP columns into their source feature -> (n_samples, n_original)."""
    mapping = original_feature_map(feature_names, categorical)
    frame = pd.DataFrame(shap_values, columns=mapping)
    return frame.T.groupby(level=0, sort=False).sum().T


def top_reasons(shap_row: pd.Series, feature_values: pd.Series, k: int = 3) -> list[dict[str, object]]:
    """Top-k features pushing this customer *towards* churn (positive SHAP)."""
    positive = shap_row[shap_row > 0].sort_values(ascending=False).head(k)
    reasons = []
    for feature, impact in positive.items():
        value = feature_values.get(feature)
        if isinstance(value, (float, np.floating)):
            value = round(float(value), 2)
        elif isinstance(value, np.integer):
            value = int(value)
        reasons.append(
            {
                "feature": feature,
                "value": value,
                "impact": round(float(impact), 4),
                "description": f"{feature} = {value} increases churn risk",
            }
        )
    return reasons
