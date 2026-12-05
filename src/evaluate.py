"""Model evaluation: metrics, diagnostic plots and business impact.

CLI (evaluates the currently served model on the held-out test set):
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for servers / CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import AppConfig, BusinessConfig, get_logger, load_config, resolve_path  # noqa: E402

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Threshold-free (ROC-AUC, PR-AUC) and threshold-based classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }  # fmt: skip


def business_impact(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly_charges: np.ndarray,
    biz: BusinessConfig,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Estimate the value of a retention campaign driven by the model.

    Every customer flagged as churn gets an offer costing ``retention_offer_cost``.
    Of the flagged customers who *would* have churned (true positives), a share
    ``retention_success_rate`` stays, preserving ``months_retained`` months of revenue.
    """
    y_pred = y_prob >= threshold
    tp_mask = y_pred & (y_true == 1)
    targeted = int(y_pred.sum())
    revenue_saved = float(monthly_charges[tp_mask].sum() * biz.retention_success_rate * biz.months_retained)
    cost = targeted * biz.retention_offer_cost
    net = revenue_saved - cost
    revenue_at_risk = float(monthly_charges[y_true == 1].sum() * biz.months_retained)
    return {
        "customers_targeted": targeted,
        "churners_caught": int(tp_mask.sum()),
        "churners_total": int((y_true == 1).sum()),
        "expected_customers_retained": round(float(tp_mask.sum() * biz.retention_success_rate), 1),
        "annual_revenue_at_risk": round(revenue_at_risk, 2),
        "estimated_revenue_saved": round(revenue_saved, 2),
        "campaign_cost": round(cost, 2),
        "net_savings": round(net, 2),
        "roi": round(net / cost, 2) if cost else 0.0,
    }


def best_threshold_for_profit(
    y_true: np.ndarray, y_prob: np.ndarray, monthly_charges: np.ndarray, biz: BusinessConfig
) -> tuple[float, float]:
    """Grid-search the decision threshold that maximises net savings."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    profits = [business_impact(y_true, y_prob, monthly_charges, biz, t)["net_savings"] for t in grid]
    idx = int(np.argmax(profits))
    return float(grid[idx]), float(profits[idx])


# --------------------------------------------------------------------------- #
# Plots (each returns the saved path so it can be logged to MLflow)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, path: Path, title: str = ""
) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (y_prob >= threshold).astype(int), display_labels=["Stay", "Churn"],
        cmap="Blues", ax=ax, colorbar=False,
    )  # fmt: skip
    ax.set_title(title or f"Confusion matrix (threshold={threshold})")
    return _save(fig, path)


def plot_roc_pr(y_true: np.ndarray, y_prob: np.ndarray, path: Path, title: str = "") -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax1.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    ax1.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax1.legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ax2.plot(rec, prec, lw=2, label=f"AP = {average_precision_score(y_true, y_prob):.3f}")
    ax2.axhline(y_true.mean(), ls="--", color="grey", lw=1, label="Baseline")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    ax2.legend(loc="upper right")
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_model_comparison(results: pd.DataFrame, path: Path) -> Path:
    metrics = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
    ax = results.set_index("model")[metrics].T.plot(kind="bar", figsize=(10, 4.5), rot=0)
    ax.set(ylim=(0, 1), title="Model comparison (test set)", ylabel="score")
    ax.legend(loc="lower right")
    return _save(ax.get_figure(), path)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def evaluate_served_model(cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Score the test split with the served model and write reports/evaluation.json."""
    from src.predict import ChurnPredictor  # local import avoids a circular dependency

    predictor = ChurnPredictor.load(cfg)
    test = pd.read_csv(resolve_path(cfg.data.test_path))
    y_true = test[cfg.data.target].to_numpy()
    y_prob = predictor.predict_proba(test)
    thr = cfg.training.decision_threshold

    report = {
        "model_version": predictor.model_version,
        "metrics": compute_metrics(y_true, y_prob, thr),
        "business": business_impact(y_true, y_prob, test["MonthlyCharges"].to_numpy(), cfg.business, thr),
    }
    best_t, best_profit = best_threshold_for_profit(y_true, y_prob, test["MonthlyCharges"].to_numpy(), cfg.business)
    report["profit_optimal_threshold"] = {"threshold": best_t, "net_savings": best_profit}

    out = resolve_path("reports/evaluation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("Evaluation report written to %s\n%s", out, json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the served churn model")
    parser.add_argument("--config", type=str, default=None)
    evaluate_served_model(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
