"""
Comprehensive evaluation metrics for academic performance prediction.
Calculates ROC-AUC, PR-AUC, F1-scores, Recall, and Confusion Matrices.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute full thresholded and threshold-free binary classification metrics without logging noise."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    pr = np.asarray(y_prob, dtype=np.float64)

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    has_both_classes = len(np.unique(yt)) >= 2

    return {
        "roc_auc": float(roc_auc_score(yt, pr)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(yt, pr)) if has_both_classes else float("nan"),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "f1_high_performing": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "recall_high_performing": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "precision_high_performing": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "f1_low_performing": float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        "recall_low_performing": float(recall_score(yt, yp, pos_label=0, zero_division=0)),
        "brier_score": float(brier_score_loss(yt, pr)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Calculate complete classification metrics suite and log a formatted summary."""
    metrics: Dict[str, Any] = {"model": model_name}
    metrics.update(compute_binary_metrics(y_true, y_pred, y_prob))

    logger.info(
        f"[{model_name}] ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"PR-AUC: {metrics['pr_auc']:.4f} | "
        f"F1 (High): {metrics['f1_high_performing']:.4f} | "
        f"Recall (High): {metrics['recall_high_performing']:.4f} | "
        f"Specificity: {metrics['specificity']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f}"
    )

    return metrics


def format_metrics_table(metrics_list: List[Dict[str, Any]], output_path: str = "outputs/tables/benchmark_results.csv") -> pd.DataFrame:
    """Format multiple model metrics into comparison table and persist to CSV."""
    df = pd.DataFrame(metrics_list)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Saved benchmark metrics to {path}")
    return df
