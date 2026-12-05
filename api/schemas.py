"""Pydantic request/response models for the churn prediction API.

Strict ``Literal`` types reject unknown category values with a clear 422 error
instead of silently producing an all-zero one-hot vector.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

INTERNET_ADDONS = (
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
)  # fmt: skip

EXAMPLE_CUSTOMER = {
    "customerID": "7590-VHVEG",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.7,
    "TotalCharges": 189.95,
}


class CustomerFeatures(BaseModel):
    """One customer record, exactly as it appears in the Telco dataset."""

    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_CUSTOMER}, extra="forbid")

    customerID: str | None = Field(default=None, max_length=64)
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, le=1000)
    TotalCharges: float | None = Field(default=None, ge=0, description="Defaults to tenure * MonthlyCharges")

    @model_validator(mode="after")
    def check_consistency(self) -> CustomerFeatures:
        """Business-rule validation mirroring the source system."""
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError("MultipleLines must be 'No phone service' when PhoneService is 'No'")
        if self.InternetService == "No":
            bad = [f for f in INTERNET_ADDONS if getattr(self, f) != "No internet service"]
            if bad:
                raise ValueError(f"{bad} must be 'No internet service' when InternetService is 'No'")
        if self.TotalCharges is None:
            self.TotalCharges = round(self.tenure * self.MonthlyCharges, 2)
        return self


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1)


class Reason(BaseModel):
    feature: str
    value: str | float | int | None
    impact: float = Field(
        description="SHAP contribution towards churn (probability units for tree models, log-odds for linear)"
    )
    description: str


class PredictionResponse(BaseModel):
    customer_id: str | None
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: bool
    risk_level: Literal["Low", "Medium", "High"]
    top_reasons: list[Reason]


class BatchResponse(BaseModel):
    model_version: str
    n_customers: int
    risk_summary: dict[str, int]
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    model_source: str | None
