"""Feature engineering as a sklearn transformer.

Keeping feature engineering *inside* the pipeline means the API, batch scoring
and training all share exactly the same logic - no training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLUMNS: list[str] = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]  # fmt: skip


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain features to a raw Telco dataframe.

    New columns:
        tenure_group       bucketed tenure (lifecycle stage)
        avg_monthly_spend  TotalCharges / tenure (historic average bill)
        charges_delta      MonthlyCharges - avg_monthly_spend (recent price increase)
        service_count      number of subscribed services (stickiness)
        has_auto_payment   1 if paying by automatic bank transfer / credit card
    """

    def __init__(
        self,
        tenure_bins: list[float] | None = None,
        tenure_labels: list[str] | None = None,
    ) -> None:
        self.tenure_bins = tenure_bins
        self.tenure_labels = tenure_labels

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FeatureEngineer:
        # Stateless transformer; fit exists for sklearn API compatibility.
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        bins = self.tenure_bins or [-1, 12, 24, 48, 60, 1000]
        labels = self.tenure_labels or ["0-12m", "13-24m", "25-48m", "49-60m", "61m+"]

        tenure = pd.to_numeric(df["tenure"], errors="coerce")
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")

        df["tenure_group"] = pd.cut(tenure, bins=bins, labels=labels).astype(object)
        # tenure=0 -> treat as 1 month to avoid division by zero.
        df["avg_monthly_spend"] = total / tenure.clip(lower=1)
        df["avg_monthly_spend"] = df["avg_monthly_spend"].where(tenure > 0, monthly)
        df["charges_delta"] = monthly - df["avg_monthly_spend"]

        services = df[[c for c in SERVICE_COLUMNS if c in df.columns]].eq("Yes").sum(axis=1)
        has_internet = df.get("InternetService", pd.Series("No", index=df.index)).ne("No")
        df["service_count"] = (services + has_internet.astype(int)).astype(float)

        df["has_auto_payment"] = (
            df.get("PaymentMethod", pd.Series("", index=df.index))
            .astype(str)
            .str.contains("automatic", case=False)
            .astype(float)
        )
        return df.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        extra = ["tenure_group", "avg_monthly_spend", "charges_delta", "service_count", "has_auto_payment"]
        return np.asarray(list(input_features or []) + extra, dtype=object)
