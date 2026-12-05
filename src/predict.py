"""Inference: load the production model and score customers with explanations.

``ChurnPredictor`` is the single inference entry point used by the FastAPI
service, the evaluation script and batch scoring - so every consumer gets the
same probabilities, risk levels and SHAP reasons.

Model resolution order (``serving.model_source``):
    registry -> ``models:/<name>@<alias>`` (falls back to the ``Production`` stage),
                then to the local copy if the registry is unreachable
    local    -> ``models/model.joblib`` written by ``src.train``

CLI (batch scoring):
    python -m src.predict --input data/processed/test.csv --output reports/predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import AppConfig, get_logger, load_config, resolve_path, resolve_tracking_uri
from src.explain import (
    aggregate_by_original,
    build_explainer,
    positive_class_shap,
    top_reasons,
    transform_for_model,
)

logger = get_logger(__name__)


class ModelNotAvailableError(RuntimeError):
    """Raised when no model can be loaded from the registry or disk."""


class ChurnPredictor:
    """Wraps a fitted pipeline with risk bucketing and SHAP-based reasons."""

    EXACT_SHAP_MAX_ROWS = 50  # larger batches use approximate tree SHAP for speed

    def __init__(
        self,
        pipeline: Any,
        cfg: AppConfig,
        background: pd.DataFrame | None = None,
        model_version: str = "unknown",
        source: str = "memory",
    ) -> None:
        self.pipeline = pipeline
        self.cfg = cfg
        self.model_version = model_version
        self.source = source
        self.model = pipeline.named_steps["model"]
        self._background = background
        self._explainer = None  # built lazily on first explanation request

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, cfg: AppConfig) -> ChurnPredictor:
        """Load according to config, falling back from registry to local."""
        if cfg.serving.model_source == "registry":
            try:
                return cls.from_registry(cfg)
            except Exception as exc:  # noqa: BLE001 - any registry failure -> fallback
                logger.warning("Registry load failed (%s); falling back to local model", exc)
        return cls.from_local(cfg)

    @classmethod
    def from_registry(cls, cfg: AppConfig) -> ChurnPredictor:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri))
        client = MlflowClient()
        name, alias = cfg.mlflow.registered_model_name, cfg.serving.model_alias
        try:
            mv = client.get_model_version_by_alias(name, alias)
        except Exception as exc:  # noqa: BLE001 - alias missing: use legacy stage
            versions = client.get_latest_versions(name, stages=["Production"])
            if not versions:
                raise ModelNotAvailableError(f"No '{alias}' alias or Production stage for {name}") from exc
            mv = versions[0]

        pipeline = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
        background = None
        try:
            bg_path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="explainer/background.csv")
            background = pd.read_csv(bg_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("No SHAP background artifact found: %s", exc)
        logger.info("Loaded %s v%s from MLflow registry (%s)", name, mv.version, cfg.mlflow.tracking_uri)
        return cls(pipeline, cfg, background, model_version=f"{name}/v{mv.version}", source="mlflow-registry")

    @classmethod
    def from_local(cls, cfg: AppConfig) -> ChurnPredictor:
        model_path = resolve_path(cfg.serving.local_model_path)
        if not model_path.exists():
            raise ModelNotAvailableError(f"No model at {model_path}. Run `make train` first.")
        pipeline = joblib.load(model_path)
        bg_path = resolve_path(cfg.serving.local_background_path)
        background = pd.read_csv(bg_path) if bg_path.exists() else None
        meta_path = resolve_path(cfg.serving.local_metadata_path)
        version = "local"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            version = f"local/{meta.get('model_name', 'model')}-{meta.get('trained_at', '')}"
        logger.info("Loaded local model from %s", model_path)
        return cls(pipeline, cfg, background, model_version=version, source="local")

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Churn probability for each row."""
        return self.pipeline.predict_proba(X)[:, 1]

    def risk_level(self, probability: float) -> str:
        t = self.cfg.serving.risk_thresholds
        if probability < t.low:
            return "Low"
        return "Medium" if probability < t.high else "High"

    def _get_explainer(self):
        if self._explainer is None:
            bg_matrix = None
            if self._background is not None:
                bg_matrix = transform_for_model(self.pipeline, self._background).matrix
            self._explainer = build_explainer(self.model, bg_matrix)
        return self._explainer

    def explain(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Per-row SHAP values aggregated to original features + engineered values."""
        transformed = transform_for_model(self.pipeline, X)
        # Exact SHAP for small requests; fast approximation for big batches.
        approximate = len(X) > self.EXACT_SHAP_MAX_ROWS
        shap_values = positive_class_shap(self._get_explainer(), transformed.matrix, approximate)
        aggregated = aggregate_by_original(shap_values, transformed.feature_names, self.cfg.features.all_categorical)
        return aggregated, transformed.engineered.reset_index(drop=True)

    def predict(self, X: pd.DataFrame, explain: bool = True) -> list[dict[str, Any]]:
        """Full prediction payload: probability, label, risk level and top reasons."""
        X = X.reset_index(drop=True)
        probs = self.predict_proba(X)
        threshold = self.cfg.training.decision_threshold

        reasons: list[list[dict[str, Any]]] = [[] for _ in range(len(X))]
        if explain:
            try:
                shap_df, values_df = self.explain(X)
                k = self.cfg.serving.top_k_reasons
                reasons = [top_reasons(shap_df.iloc[i], values_df.iloc[i], k) for i in range(len(X))]
            except Exception:  # noqa: BLE001 - explanations must never break scoring
                logger.exception("SHAP explanation failed; returning predictions without reasons")

        id_col = self.cfg.data.id_column
        return [
            {
                "customer_id": X.at[i, id_col] if id_col in X.columns else None,
                "churn_probability": round(float(p), 4),
                "churn_prediction": bool(p >= threshold),
                "risk_level": self.risk_level(float(p)),
                "top_reasons": reasons[i],
            }
            for i, p in enumerate(probs)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch churn scoring")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-explain", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    predictor = ChurnPredictor.load(cfg)
    df = pd.read_csv(args.input)
    results = predictor.predict(df, explain=not args.no_explain)

    out = pd.DataFrame(results)
    out["top_reasons"] = out["top_reasons"].apply(lambda r: "; ".join(x["feature"] for x in r))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    logger.info("Scored %d customers -> %s | risk mix: %s",
                len(out), args.output, out["risk_level"].value_counts().to_dict())  # fmt: skip


if __name__ == "__main__":
    main()
