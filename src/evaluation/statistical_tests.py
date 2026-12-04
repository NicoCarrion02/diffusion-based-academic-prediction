"""
Statistical inference for independent held-out test set comparisons.
"""

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, recall_score

logger = logging.getLogger(__name__)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni FWER adjustment, preserving NaN entries."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full_like(p_arr, np.nan, dtype=np.float64)
    finite_idx = np.where(np.isfinite(p_arr))[0]
    m = len(finite_idx)
    if m == 0:
        return adjusted

    finite_p = np.clip(p_arr[finite_idx], 0.0, 1.0)
    order = np.argsort(finite_p, kind="mergesort")
    sorted_p = finite_p[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    step_down = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))

    inv_out = np.empty(m, dtype=np.float64)
    inv_out[order] = step_down
    adjusted[finite_idx] = inv_out
    return adjusted


def _exact_mcnemar_pvalue(correct_b: np.ndarray, correct_a: np.ndarray) -> Tuple[int, int, float]:
    """Exact two-sided binomial McNemar test on discordant binary predictions."""
    b = int(np.sum(correct_b & (~correct_a)))
    c = int(np.sum((~correct_b) & correct_a))
    n_disc = b + c
    if n_disc == 0:
        return 0, 0, 1.0
    p_val = float(stats.binomtest(b, n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return b, c, p_val


def _wilcoxon_paired_loss_test(errors_b: np.ndarray, errors_a: np.ndarray) -> Tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test on per-sample Brier squared errors."""
    diffs = np.asarray(errors_b, dtype=np.float64) - np.asarray(errors_a, dtype=np.float64)
    if len(diffs) == 0 or np.allclose(diffs, 0.0):
        return 0.0, 1.0
    try:
        res = stats.wilcoxon(errors_b, errors_a, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return float("nan"), float("nan")


def compute_holdout_two_test_pair(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    preds_a: np.ndarray,
    probs_b: np.ndarray,
    preds_b: np.ndarray,
    comparison_a: str,
    comparison_b: str,
    block: str = "Block A",
) -> pd.DataFrame:
    """
    Evaluate a paired holdout comparison with:
      1. Two-sided paired Wilcoxon signed-rank test on per-sample Brier squared error
         across the full test set (N) and positive-class subset (N_1).
      2. Two-sided Exact McNemar binomial test on discordant predictions at tau=0.50
         for positive-class Recall (N_1) and Overall Accuracy (N).
    """
    y_arr = np.asarray(y_true, dtype=int)
    pa_arr = np.asarray(probs_a, dtype=np.float64)
    ha_arr = np.asarray(preds_a, dtype=int)
    pb_arr = np.asarray(probs_b, dtype=np.float64)
    hb_arr = np.asarray(preds_b, dtype=int)

    idx_1 = np.where(y_arr == 1)[0]
    n_all = int(len(y_arr))
    n1 = int(len(idx_1))

    brier_a_all = (y_arr - pa_arr) ** 2
    brier_b_all = (y_arr - pb_arr) ** 2
    w_stat_all, w_p_all = _wilcoxon_paired_loss_test(brier_b_all, brier_a_all)
    if n1 > 0:
        w_stat_c1, w_p_c1 = _wilcoxon_paired_loss_test(brier_b_all[idx_1], brier_a_all[idx_1])
        brier_val_a_c1 = float(np.mean(brier_a_all[idx_1]))
        brier_val_b_c1 = float(np.mean(brier_b_all[idx_1]))
    else:
        w_stat_c1, w_p_c1 = float("nan"), float("nan")
        brier_val_a_c1, brier_val_b_c1 = float("nan"), float("nan")

    mc_b_all, mc_c_all, mc_p_all = _exact_mcnemar_pvalue(hb_arr == y_arr, ha_arr == y_arr)
    if n1 > 0:
        mc_b_c1, mc_c_c1, mc_p_c1 = _exact_mcnemar_pvalue(hb_arr[idx_1] == 1, ha_arr[idx_1] == 1)
    else:
        mc_b_c1, mc_c_c1, mc_p_c1 = 0, 0, float("nan")

    val_acc_a = float(accuracy_score(y_arr, ha_arr))
    val_acc_b = float(accuracy_score(y_arr, hb_arr))
    val_rec_a = float(recall_score(y_arr, ha_arr, pos_label=1, zero_division=0))
    val_rec_b = float(recall_score(y_arr, hb_arr, pos_label=1, zero_division=0))
    val_brier_a = float(np.mean(brier_a_all))
    val_brier_b = float(np.mean(brier_b_all))

    rows = [
        {
            "block": block,
            "comparison_a": comparison_a,
            "comparison_b": comparison_b,
            "metric": "Brier Score (Full Test)",
            "subset": f"Full Test (N={n_all})",
            "n_samples": n_all,
            "value_a": val_brier_a,
            "value_b": val_brier_b,
            "difference_b_minus_a": val_brier_b - val_brier_a,
            "test_name": "Paired Wilcoxon Signed-Rank",
            "wilcoxon_statistic": w_stat_all,
            "mcnemar_b_only_correct": np.nan,
            "mcnemar_a_only_correct": np.nan,
            "p_value": w_p_all,
        },
        {
            "block": block,
            "comparison_a": comparison_a,
            "comparison_b": comparison_b,
            "metric": "Brier Score (Class 1)",
            "subset": f"Class 1 Subset (N={n1})",
            "n_samples": n1,
            "value_a": brier_val_a_c1,
            "value_b": brier_val_b_c1,
            "difference_b_minus_a": brier_val_b_c1 - brier_val_a_c1,
            "test_name": "Paired Wilcoxon Signed-Rank",
            "wilcoxon_statistic": w_stat_c1,
            "mcnemar_b_only_correct": np.nan,
            "mcnemar_a_only_correct": np.nan,
            "p_value": w_p_c1,
        },
        {
            "block": block,
            "comparison_a": comparison_a,
            "comparison_b": comparison_b,
            "metric": "Recall (High Performing)",
            "subset": f"Class 1 Subset (N={n1})",
            "n_samples": n1,
            "value_a": val_rec_a,
            "value_b": val_rec_b,
            "difference_b_minus_a": val_rec_b - val_rec_a,
            "test_name": "Exact McNemar Binomial",
            "wilcoxon_statistic": np.nan,
            "mcnemar_b_only_correct": float(mc_b_c1),
            "mcnemar_a_only_correct": float(mc_c_c1),
            "p_value": mc_p_c1,
        },
        {
            "block": block,
            "comparison_a": comparison_a,
            "comparison_b": comparison_b,
            "metric": "Overall Accuracy",
            "subset": f"Full Test (N={n_all})",
            "n_samples": n_all,
            "value_a": val_acc_a,
            "value_b": val_acc_b,
            "difference_b_minus_a": val_acc_b - val_acc_a,
            "test_name": "Exact McNemar Binomial",
            "wilcoxon_statistic": np.nan,
            "mcnemar_b_only_correct": float(mc_b_all),
            "mcnemar_a_only_correct": float(mc_c_all),
            "p_value": mc_p_all,
        },
    ]
    return pd.DataFrame(rows)


def compute_holdout_two_test_blocks(
    y_true: np.ndarray,
    comparisons: Sequence[Tuple[str, str, np.ndarray, np.ndarray, str, np.ndarray, np.ndarray]],
    output_path: Optional[str] = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Run paired Wilcoxon (Brier error) and Exact McNemar (Recall & Accuracy) across
    grouped comparison blocks with per-block Holm-Bonferroni FWER adjustment.
    """
    frames: List[pd.DataFrame] = []
    for block_name, label_a, probs_a, preds_a, label_b, probs_b, preds_b in comparisons:
        frames.append(
            compute_holdout_two_test_pair(
                y_true=y_true,
                probs_a=probs_a,
                preds_a=preds_a,
                probs_b=probs_b,
                preds_b=preds_b,
                comparison_a=label_a,
                comparison_b=label_b,
                block=block_name,
            )
        )

    if not frames:
        return pd.DataFrame()

    out_df = pd.concat(frames, ignore_index=True)
    out_df["p_value_holm_block"] = np.nan

    for block_name in out_df["block"].drop_duplicates():
        mask = out_df["block"] == block_name
        raw_p = out_df.loc[mask, "p_value"].to_numpy(dtype=np.float64)
        out_df.loc[mask, "p_value_holm_block"] = holm_bonferroni_adjust(raw_p)

    raw_arr = out_df["p_value"].to_numpy(dtype=np.float64)
    holm_arr = out_df["p_value_holm_block"].to_numpy(dtype=np.float64)
    out_df["significant_05"] = np.where(np.isfinite(raw_arr), raw_arr < alpha, False)
    out_df["significant_holm_block_05"] = np.where(np.isfinite(holm_arr), holm_arr < alpha, False)

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(p, index=False)
        logger.info(f"Saved held-out statistical test table to: {p}")
    return out_df
