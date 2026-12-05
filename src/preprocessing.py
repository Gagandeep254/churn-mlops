"""Data cleaning and the sklearn preprocessing (ColumnTransformer) definition.

Two clearly separated stages:

1. ``clean_data`` - deterministic, row-level fixes applied once to the raw file
   (dtypes, blanks, duplicates, target encoding). No statistics are learned, so
   it is safe to run before the train/test split.
2. ``build_preprocessor`` - learned transformations (imputation, outlier
   clipping, scaling, one-hot encoding) that live *inside* the model pipeline
   and are therefore fit on training folds only (no leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FeatureConfig, get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Stage 1: cleaning
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame, target: str = "Churn", id_column: str = "customerID") -> pd.DataFrame:
    """Return a cleaned copy of the raw Telco dataframe.

    * strips whitespace in string columns
    * converts ``TotalCharges`` (object in the raw file) to float; blanks occur
      only for tenure == 0 customers, so they are filled with 0 (nothing billed yet)
    * removes exact duplicate rows and duplicate customer IDs
    * maps the target ``Yes/No`` -> ``1/0``
    """
    df = df.copy()
    n_start = len(df)

    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())

    # Wrong dtype: TotalCharges arrives as text with " " for new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace("", np.nan), errors="coerce")
    n_missing = int(df["TotalCharges"].isna().sum())
    if n_missing:
        # New customers have not been billed yet -> total = monthly * tenure (= 0).
        fill = df["MonthlyCharges"] * df["tenure"]
        df["TotalCharges"] = df["TotalCharges"].fillna(fill)
        logger.info("Imputed %d missing TotalCharges values (tenure=0 customers)", n_missing)

    df = df.drop_duplicates()
    if id_column in df.columns:
        df = df.drop_duplicates(subset=id_column, keep="first")
    logger.info("Removed %d duplicate rows", n_start - len(df))

    if target in df.columns and df[target].dtype == object:
        df[target] = df[target].map({"Yes": 1, "No": 0})
        unknown = df[target].isna().sum()
        if unknown:
            logger.warning("Dropping %d rows with unknown target labels", unknown)
            df = df.dropna(subset=[target])
        df[target] = df[target].astype(int)

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    report_outliers(df, ["tenure", "MonthlyCharges", "TotalCharges"])
    return df.reset_index(drop=True)


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Tukey fences: [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def report_outliers(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> dict[str, int]:
    """Log (but do not modify) the number of IQR outliers per numeric column."""
    counts: dict[str, int] = {}
    for col in columns:
        lo, hi = iqr_bounds(df[col], k)
        counts[col] = int(((df[col] < lo) | (df[col] > hi)).sum())
    logger.info("IQR outlier counts: %s", counts)
    return counts


# --------------------------------------------------------------------------- #
# Stage 2: learned preprocessing
# --------------------------------------------------------------------------- #
class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to IQR fences learned on the training data.

    Protects linear models from extreme values at inference time (e.g. a typo
    of MonthlyCharges=9999 sent to the API) without dropping rows.
    """

    def __init__(self, k: float = 1.5) -> None:
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> IQRClipper:
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        return np.asarray(input_features if input_features is not None else [], dtype=object)


def build_preprocessor(features: FeatureConfig) -> ColumnTransformer:
    """ColumnTransformer: impute -> clip -> scale (numeric), impute -> one-hot (categorical)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", IQRClipper(k=features.outlier_iqr_multiplier)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, features.all_numeric),
            ("cat", categorical_pipe, features.all_categorical),
        ],
        remainder="drop",  # drops customerID and anything unexpected
        verbose_feature_names_out=True,
    )
