"""Data ingestion: download, validate and load the Telco Customer Churn dataset.

Also provides a realistic *synthetic* generator with the same schema, used by
unit tests and CI so they never depend on network access.

CLI:
    python -m src.data_ingestion               # download the real dataset
    python -m src.data_ingestion --synthetic 2000
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AppConfig, get_logger, load_config, resolve_path

logger = get_logger(__name__)

EXPECTED_COLUMNS: list[str] = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]  # fmt: skip

INTERNET_ADDONS: list[str] = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]  # fmt: skip


class SchemaError(ValueError):
    """Raised when the input data does not match the expected schema."""


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    """Fail fast if required columns are missing."""
    missing = sorted(set(required or EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")


def download_data(url: str, dest: Path, timeout: int = 60) -> Path:
    """Download the CSV to ``dest`` (no-op if it already exists)."""
    if dest.exists():
        logger.info("Raw data already present at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (trusted URL from config)
        dest.write_bytes(resp.read())
    logger.info("Saved raw data to %s (%.1f KB)", dest, dest.stat().st_size / 1024)
    return dest


def load_raw_data(cfg: AppConfig, download: bool = True) -> pd.DataFrame:
    """Load the raw CSV, downloading it first if necessary."""
    raw_path = resolve_path(cfg.data.raw_path)
    if not raw_path.exists():
        if not download:
            raise FileNotFoundError(f"{raw_path} not found. Run `make data` or see README for download steps.")
        download_data(cfg.data.url, raw_path)
    df = pd.read_csv(raw_path)
    validate_schema(df)
    logger.info("Loaded raw data: %d rows x %d cols", *df.shape)
    return df


def generate_synthetic_data(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate Telco-like data with a realistic churn signal.

    Mimics the quirks of the real file: ``TotalCharges`` is a string column with
    blanks for brand-new customers, and a handful of duplicate rows exist.
    """
    rng = np.random.default_rng(seed)
    yes_no = np.array(["Yes", "No"])

    tenure = rng.integers(0, 73, n_rows)
    phone = rng.choice(yes_no, n_rows, p=[0.9, 0.1])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n_rows, p=[0.34, 0.44, 0.22])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.21, 0.24])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"],
        n_rows,
    )  # fmt: skip

    df = pd.DataFrame(
        {
            "customerID": [f"{i:04d}-SYNTH" for i in range(n_rows)],
            "gender": rng.choice(["Male", "Female"], n_rows),
            "SeniorCitizen": rng.choice([0, 1], n_rows, p=[0.84, 0.16]),
            "Partner": rng.choice(yes_no, n_rows),
            "Dependents": rng.choice(yes_no, n_rows, p=[0.3, 0.7]),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(yes_no, n_rows)),
            "InternetService": internet,
            "Contract": contract,
            "PaperlessBilling": rng.choice(yes_no, n_rows, p=[0.6, 0.4]),
            "PaymentMethod": payment,
        }
    )
    for col in INTERNET_ADDONS:
        df[col] = np.where(internet == "No", "No internet service", rng.choice(yes_no, n_rows))

    base = np.select([internet == "Fiber optic", internet == "DSL"], [70.0, 45.0], 20.0)
    monthly = np.round(base + rng.normal(10, 8, n_rows).clip(0, None), 2)
    df["MonthlyCharges"] = monthly
    total = np.round(monthly * tenure * rng.uniform(0.95, 1.05, n_rows), 2)
    df["TotalCharges"] = np.where(tenure == 0, " ", total.astype(str))

    # Churn signal: month-to-month, fiber, e-check and short tenure raise risk.
    logit = (
        -1.6
        + 1.3 * (contract == "Month-to-month")
        + 0.8 * (internet == "Fiber optic")
        + 0.6 * (payment == "Electronic check")
        - 0.035 * tenure
        + 0.4 * df["SeniorCitizen"].to_numpy()
    )
    df["Churn"] = np.where(rng.random(n_rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    # Inject a few exact duplicates like messy real-world extracts.
    dupes = df.sample(n=max(1, n_rows // 200), random_state=seed)
    return pd.concat([df, dupes], ignore_index=True)[EXPECTED_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the Telco churn dataset")
    parser.add_argument("--synthetic", type=int, default=0, help="Generate N synthetic rows instead")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = resolve_path(cfg.data.raw_path)
    if args.synthetic:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic_data(args.synthetic, cfg.project.random_state).to_csv(raw_path, index=False)
        logger.info("Wrote %d synthetic rows to %s", args.synthetic, raw_path)
    else:
        download_data(cfg.data.url, raw_path)


if __name__ == "__main__":
    main()
