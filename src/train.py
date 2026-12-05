"""Training pipeline: clean -> split -> tune (Optuna) -> compare -> explain -> register.

Every candidate model gets its own nested MLflow run with params, CV + test
metrics, plots and the serialized pipeline. The winner (best CV score) is
registered in the MLflow Model Registry, moved to *Staging*, and promoted to
*Production* only if it passes the quality gate AND beats the current champion.

CLI:
    python -m src.train                         # full run using configs/config.yaml
    python -m src.train --n-trials 5            # faster
    python -m src.train --synthetic 2000        # offline smoke test (CI)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src.config import (  # noqa: E402
    PROJECT_ROOT,
    AppConfig,
    get_logger,
    load_config,
    resolve_path,
    resolve_tracking_uri,
)
from src.data_ingestion import generate_synthetic_data, load_raw_data  # noqa: E402
from src.evaluate import (  # noqa: E402
    business_impact,
    compute_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_pr,
)
from src.explain import (  # noqa: E402
    aggregate_by_original,
    build_explainer,
    positive_class_shap,
    transform_for_model,
)
from src.features import FeatureEngineer  # noqa: E402
from src.preprocessing import build_preprocessor, clean_data  # noqa: E402

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

FIG_DIR = resolve_path("reports/figures")


# --------------------------------------------------------------------------- #
# Model factory
# --------------------------------------------------------------------------- #
def suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Optuna search space per model family."""
    if model_name == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        }
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    raise ValueError(f"Unknown model: {model_name}")


def build_estimator(model_name: str, params: dict[str, Any], cfg: AppConfig, pos_weight: float):
    """Instantiate an estimator with the configured class-imbalance handling."""
    rs = cfg.project.random_state
    weighted = cfg.training.imbalance_strategy == "class_weight"
    if model_name == "logistic_regression":
        return LogisticRegression(
            **params, solver="liblinear", max_iter=2000,
            class_weight="balanced" if weighted else None, random_state=rs,
        )  # fmt: skip
    if model_name == "random_forest":
        return RandomForestClassifier(
            **params, class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1, random_state=rs,
        )  # fmt: skip
    if model_name == "xgboost":
        return XGBClassifier(
            **params, scale_pos_weight=pos_weight if weighted else 1.0,
            eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=rs,
        )  # fmt: skip
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(estimator, cfg: AppConfig):
    """features -> preprocessor -> [SMOTE] -> model.

    With SMOTE we use imblearn's Pipeline so oversampling happens only during
    ``fit`` (inside each CV fold) and never at prediction time.
    """
    steps = [
        ("features", FeatureEngineer(cfg.features.tenure_bins, cfg.features.tenure_labels)),
        ("preprocessor", build_preprocessor(cfg.features)),
    ]
    if cfg.training.imbalance_strategy == "smote":
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline([*steps, ("smote", SMOTE(random_state=cfg.project.random_state)),
                            ("model", estimator)])  # fmt: skip
    return Pipeline([*steps, ("model", estimator)])


# --------------------------------------------------------------------------- #
# Tuning
# --------------------------------------------------------------------------- #
def tune_model(model_name: str, X: pd.DataFrame, y: pd.Series, cfg: AppConfig, n_trials: int) -> optuna.Study:
    """Maximise the CV metric with Optuna's TPE sampler (+ median pruning)."""
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    cv = StratifiedKFold(cfg.training.cv_folds, shuffle=True, random_state=cfg.project.random_state)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        pipe = build_pipeline(build_estimator(model_name, params, cfg, pos_weight), cfg)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=cfg.training.optimize_metric, n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.project.random_state),
        study_name=f"{model_name}-tuning",
    )
    study.optimize(objective, n_trials=n_trials, timeout=cfg.training.optuna_timeout_seconds)
    return study


# --------------------------------------------------------------------------- #
# Explainability artefacts
# --------------------------------------------------------------------------- #
def log_shap_plots(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, cfg: AppConfig) -> list[Path]:
    """SHAP summary (beeswarm), global importance bar and a force plot for the riskiest customer."""
    rs = cfg.project.random_state
    sample = X_test.sample(min(cfg.training.shap_sample_size, len(X_test)), random_state=rs)
    background = X_train.sample(min(cfg.training.background_sample_size, len(X_train)), random_state=rs)

    model = pipeline.named_steps["model"]
    t = transform_for_model(pipeline, sample)
    explainer = build_explainer(model, transform_for_model(pipeline, background).matrix)
    values = positive_class_shap(explainer, t.matrix)
    clean_names = [n.split("__", 1)[-1] for n in t.feature_names]
    paths: list[Path] = []

    # 1) Beeswarm summary on the encoded features.
    shap.summary_plot(values, t.matrix, feature_names=clean_names, show=False, max_display=15)
    plt.title("SHAP summary - impact on churn")
    paths.append(_savefig(FIG_DIR / "shap_summary.png"))

    # 2) Global importance aggregated to business features.
    agg = aggregate_by_original(values, t.feature_names, cfg.features.all_categorical)
    importance = agg.abs().mean().sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set(title="Mean |SHAP| by feature (one-hot aggregated)", xlabel="mean |SHAP value|")
    paths.append(_savefig(FIG_DIR / "shap_importance.png", fig))

    # 3) Force plot for the highest-risk customer in the sample.
    idx = int(np.argmax(pipeline.predict_proba(sample)[:, 1]))
    base = np.ravel(explainer.expected_value)
    base_value = float(base[-1])  # positive class for multi-output explainers
    row_values = t.engineered.iloc[idx].reindex(agg.columns)
    row_values = row_values.map(lambda v: round(v, 2) if isinstance(v, float) else v)
    shap.force_plot(base_value, agg.iloc[idx].to_numpy(), row_values, matplotlib=True,
                    show=False, figsize=(18, 4), text_rotation=15)  # fmt: skip
    paths.append(_savefig(FIG_DIR / "shap_force_high_risk.png"))
    return paths


def _savefig(path: Path, fig: plt.Figure | None = None) -> Path:
    fig = fig or plt.gcf()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
    return path


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def register_and_promote(run_id: str, test_roc_auc: float, cfg: AppConfig) -> dict[str, Any]:
    """Register -> Staging -> (quality gate + champion check) -> Production."""
    client = MlflowClient()
    name = cfg.mlflow.registered_model_name
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    for _ in range(30):  # remote registries register asynchronously
        if client.get_model_version(name, mv.version).status == "READY":
            break
        time.sleep(1)

    client.transition_model_version_stage(name, mv.version, "Staging")
    client.set_registered_model_alias(name, "staging", mv.version)
    logger.info("Registered %s v%s -> Staging", name, mv.version)

    champion_auc = -1.0
    try:
        champ = client.get_model_version_by_alias(name, cfg.serving.model_alias)
        champion_auc = client.get_run(champ.run_id).data.metrics.get("test_roc_auc", -1.0)
    except Exception:  # noqa: BLE001 - no champion yet
        logger.info("No current champion; first model will be promoted if it passes the gate")

    passes_gate = test_roc_auc >= cfg.mlflow.promotion_min_roc_auc
    beats_champion = test_roc_auc >= champion_auc
    promoted = passes_gate and beats_champion
    if promoted:
        client.transition_model_version_stage(name, mv.version, "Production", archive_existing_versions=True)
        client.set_registered_model_alias(name, cfg.serving.model_alias, mv.version)
        logger.info("Promoted %s v%s -> Production (ROC-AUC %.4f)", name, mv.version, test_roc_auc)
    else:
        logger.warning(
            "v%s NOT promoted (ROC-AUC %.4f, gate %.2f, champion %.4f)",
            mv.version, test_roc_auc, cfg.mlflow.promotion_min_roc_auc, champion_auc,
        )  # fmt: skip
    return {"version": int(mv.version), "promoted": promoted, "champion_roc_auc": champion_auc}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def prepare_data(cfg: AppConfig, synthetic_rows: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load + clean data, then persist a stratified train/test split."""
    raw = generate_synthetic_data(synthetic_rows, cfg.project.random_state) if synthetic_rows else load_raw_data(cfg)
    df = clean_data(raw, cfg.data.target, cfg.data.id_column)
    processed = resolve_path(cfg.data.processed_path)
    processed.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed, index=False)

    train, test = train_test_split(
        df, test_size=cfg.data.test_size, stratify=df[cfg.data.target],
        random_state=cfg.project.random_state,
    )  # fmt: skip
    train.to_csv(resolve_path(cfg.data.train_path), index=False)
    test.to_csv(resolve_path(cfg.data.test_path), index=False)
    logger.info("Train %d rows | Test %d rows | churn rate %.1f%%",
                len(train), len(test), 100 * df[cfg.data.target].mean())  # fmt: skip
    return train, test


def run_training(cfg: AppConfig, n_trials: int | None = None, synthetic_rows: int = 0) -> dict[str, Any]:
    train, test = prepare_data(cfg, synthetic_rows)
    target, id_col = cfg.data.target, cfg.data.id_column
    X_train, y_train = train.drop(columns=[target, id_col]), train[target]
    X_test, y_test = test.drop(columns=[target, id_col]), test[target]
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    thr = cfg.training.decision_threshold
    n_trials = n_trials or cfg.training.n_trials

    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri))
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    results: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    with mlflow.start_run(run_name=f"comparison-{datetime.now():%Y%m%d-%H%M}") as parent:
        mlflow.log_params({
            "imbalance_strategy": cfg.training.imbalance_strategy, "n_trials": n_trials,
            "cv_folds": cfg.training.cv_folds, "n_train": len(X_train), "n_test": len(X_test),
            "synthetic_data": bool(synthetic_rows),
        })  # fmt: skip

        for model_name in cfg.training.models:
            with mlflow.start_run(run_name=model_name, nested=True) as child:
                start = time.time()
                logger.info("Tuning %s with %d Optuna trials ...", model_name, n_trials)
                study = tune_model(model_name, X_train, y_train, cfg, n_trials)

                pipe = build_pipeline(build_estimator(model_name, study.best_params, cfg, pos_weight), cfg)
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_test)[:, 1]
                metrics = compute_metrics(y_test.to_numpy(), y_prob, thr)
                biz = business_impact(y_test.to_numpy(), y_prob, X_test["MonthlyCharges"].to_numpy(),
                                      cfg.business, thr)  # fmt: skip

                mlflow.set_tag("model_family", model_name)
                mlflow.log_params({"model": model_name, **study.best_params})
                mlflow.log_metric(f"cv_{cfg.training.optimize_metric}", study.best_value)
                mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
                mlflow.log_metrics({f"biz_{k}": float(v) for k, v in biz.items()})
                mlflow.log_metric("train_seconds", time.time() - start)

                fig_dir = FIG_DIR / model_name
                mlflow.log_artifact(
                    str(
                        plot_confusion_matrix(
                            y_test.to_numpy(), y_prob, thr, fig_dir / "confusion_matrix.png", model_name
                        )
                    ),
                    "plots",
                )
                mlflow.log_artifact(str(plot_roc_pr(
                    y_test.to_numpy(), y_prob, fig_dir / "roc_pr.png", model_name)), "plots")  # fmt: skip
                trials_csv = fig_dir / "optuna_trials.csv"
                study.trials_dataframe().to_csv(trials_csv, index=False)
                mlflow.log_artifact(str(trials_csv), "optuna")

                mlflow.sklearn.log_model(
                    pipe, artifact_path="model",
                    signature=infer_signature(X_test.head(50), y_prob[:50]),
                    input_example=X_test.head(3),
                    code_paths=[str(PROJECT_ROOT / "src")],
                    pip_requirements=str(PROJECT_ROOT / "requirements.txt"),
                )  # fmt: skip
                results.append({"model": model_name, "run_id": child.info.run_id,
                                "cv_score": study.best_value, **metrics, **biz})  # fmt: skip
                fitted[model_name] = pipe
                logger.info("%s | CV %s=%.4f | test ROC-AUC=%.4f PR-AUC=%.4f F1=%.4f",
                            model_name, cfg.training.optimize_metric, study.best_value,
                            metrics["roc_auc"], metrics["pr_auc"], metrics["f1"])  # fmt: skip

        # ---- comparison & selection (by CV score -> test set stays unbiased) ----
        table = pd.DataFrame(results).sort_values("cv_score", ascending=False)
        comparison_csv = resolve_path("reports/model_comparison.csv")
        comparison_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(comparison_csv, index=False)
        mlflow.log_artifact(str(comparison_csv))
        mlflow.log_artifact(str(plot_model_comparison(table, FIG_DIR / "model_comparison.png")), "plots")

        best = table.iloc[0]
        best_name, best_pipe = best["model"], fitted[best["model"]]
        mlflow.set_tag("best_model", best_name)
        logger.info("Best model: %s (CV %.4f, test ROC-AUC %.4f)", best_name, best["cv_score"], best["roc_auc"])

        # ---- SHAP + background sample, logged to the winning run ----
        background = X_train.sample(min(cfg.training.background_sample_size, len(X_train)),
                                    random_state=cfg.project.random_state)  # fmt: skip
        bg_path = resolve_path(cfg.serving.local_background_path)
        bg_path.parent.mkdir(parents=True, exist_ok=True)
        background.to_csv(bg_path, index=False)
        with mlflow.start_run(run_id=best["run_id"], nested=True):
            mlflow.log_artifact(str(bg_path), "explainer")
            for p in log_shap_plots(best_pipe, X_train, X_test, cfg):
                mlflow.log_artifact(str(p), "shap")

        registry = register_and_promote(best["run_id"], float(best["roc_auc"]), cfg)

    # ---- local copy for offline serving / registry fallback ----
    joblib.dump(best_pipe, resolve_path(cfg.serving.local_model_path))
    metadata = {
        "model_name": best_name, "trained_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "mlflow_parent_run": parent.info.run_id, "mlflow_run_id": best["run_id"],
        "registry": registry, "threshold": thr,
        "test_metrics": {k: float(best[k]) for k in ["roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy"]},
        "business": {k: float(best[k]) for k in ["customers_targeted", "churners_caught",
                                                  "estimated_revenue_saved", "campaign_cost", "net_savings"]},
    }  # fmt: skip
    resolve_path(cfg.serving.local_metadata_path).write_text(json.dumps(metadata, indent=2))
    resolve_path("reports/metrics.json").write_text(json.dumps(metadata, indent=2))

    printable = table[["model", "cv_score", "roc_auc", "pr_auc", "precision", "recall", "f1", "net_savings"]]
    logger.info("\n%s", printable.round(4).to_string(index=False))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register the churn model")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--n-trials", type=int, default=None, help="Override Optuna trials per model")
    parser.add_argument("--synthetic", type=int, default=0, help="Train on N synthetic rows (offline smoke test)")
    args = parser.parse_args()
    run_training(load_config(args.config), args.n_trials, args.synthetic)


if __name__ == "__main__":
    main()
