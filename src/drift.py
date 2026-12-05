"""Data drift monitoring with Evidently.

Compares a *reference* dataset (training data) against *current* production
data and writes an HTML report + JSON summary. ``--simulate`` perturbs the
current data (price rise + contract mix shift) to demonstrate an alert.

Supports both the legacy (<0.7, ``evidently.report``) and new (>=0.7) APIs.

CLI:
    python -m src.drift                 # train vs test split (expect no drift)
    python -m src.drift --simulate      # injected drift (expect an alert)
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppConfig, get_logger, load_config, resolve_path

logger = get_logger(__name__)


def simulate_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create a plausible drifted batch: +25% prices, more month-to-month & fiber."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["MonthlyCharges"] = (out["MonthlyCharges"] * 1.25).round(2)
    out["TotalCharges"] = (out["TotalCharges"] * 1.25).round(2)
    flip = rng.random(len(out)) < 0.4
    out.loc[flip, "Contract"] = "Month-to-month"
    out.loc[flip & (out["InternetService"] == "DSL"), "InternetService"] = "Fiber optic"
    out["tenure"] = (out["tenure"] * 0.6).round().astype(int)
    return out


def _run_evidently(reference: pd.DataFrame, current: pd.DataFrame, html_path: str) -> dict[str, Any]:
    """Run Evidently's DataDriftPreset and return {drift_share, n_drifted, dataset_drift}."""
    try:  # Evidently >= 0.7
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(reference_data=reference, current_data=current)
        snapshot.save_html(html_path)
        for metric in snapshot.dict()["metrics"]:
            name = str(metric.get("metric_name") or metric.get("metric_id", ""))
            if "DriftedColumnsCount" in name:
                value = metric["value"]
                return {"n_drifted": int(value["count"]), "drift_share": float(value["share"])}
        raise RuntimeError("DriftedColumnsCount metric not found in Evidently output")
    except ImportError:  # Evidently 0.4.x - 0.6.x
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(html_path)
        result = report.as_dict()["metrics"][0]["result"]
        return {
            "n_drifted": int(result["number_of_drifted_columns"]),
            "drift_share": float(result["share_of_drifted_columns"]),
        }


def run_drift_check(reference: pd.DataFrame, current: pd.DataFrame, cfg: AppConfig) -> dict[str, Any]:
    cols = cfg.features.raw_features
    html_path = resolve_path(cfg.drift.report_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    result = _run_evidently(reference[cols], current[cols], str(html_path))
    result["n_columns"] = len(cols)
    result["threshold"] = cfg.drift.drift_share_threshold
    result["drift_detected"] = result["drift_share"] > cfg.drift.drift_share_threshold
    # Project-relative path: never leak the local machine's directory layout into reports.
    result["report_html"] = cfg.drift.report_path

    resolve_path(cfg.drift.summary_path).write_text(json.dumps(result, indent=2))
    level = logger.warning if result["drift_detected"] else logger.info
    level("Drift check: %d/%d columns drifted (share %.2f, threshold %.2f) -> %s",
          result["n_drifted"], len(cols), result["drift_share"], result["threshold"],
          "ALERT: retrain recommended" if result["drift_detected"] else "OK")  # fmt: skip
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidently data drift check")
    parser.add_argument("--simulate", action="store_true", help="Inject synthetic drift into current data")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    reference = pd.read_csv(resolve_path(cfg.data.train_path))
    current = pd.read_csv(resolve_path(cfg.data.test_path))
    if args.simulate:
        current = simulate_drift(current, cfg.project.random_state)
    run_drift_check(reference, current, cfg)


if __name__ == "__main__":
    main()
