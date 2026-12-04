"""
Model Explainability module using SHAP (SHapley Additive exPlanations).
Provides publication-ready attribution routines:
- Exact TreeExplainer for tree-based models (XGBoost, Random Forest)
- Opt-in cached two-tier PermutationExplainer for non-tree models (e.g., TabPFNv3)
- Beeswarm summary plots, global mean |SHAP| bar charts, contrastive student waterfalls,
  and cross-model SHAP rank concordance analysis
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import shap

logger = logging.getLogger(__name__)

# Patch SHAP TreeExplainer for modern XGBoost 3.x base_score format '[5E-1]'
try:
    import shap.explainers._tree as _tree_mod
    _orig_decode_ubjson = _tree_mod.decode_ubjson_buffer

    def _patched_decode_ubjson_buffer(fd):
        jmodel = _orig_decode_ubjson(fd)
        try:
            if "learner" in jmodel and "learner_model_param" in jmodel["learner"]:
                lmp = jmodel["learner"]["learner_model_param"]
                if "base_score" in lmp and isinstance(lmp["base_score"], str):
                    lmp["base_score"] = lmp["base_score"].strip("[]")
        except Exception:
            pass
        return jmodel

    _tree_mod.decode_ubjson_buffer = _patched_decode_ubjson_buffer
except Exception as e:
    logger.debug(f"SHAP TreeExplainer patch notice: {e}")


def _to_feature_dataframe(
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    cols = list(feature_names) if feature_names is not None else [f"feat_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def _align_display_data(
    display_data: Optional[Union[pd.DataFrame, np.ndarray]],
    feature_names: List[str],
    expected_rows: int,
) -> Optional[np.ndarray]:
    """Align optional unscaled/unencoded display_data to match SHAP feature order and row count."""
    if display_data is None:
        return None
    if isinstance(display_data, pd.DataFrame):
        if all(c in display_data.columns for c in feature_names):
            aligned = display_data[feature_names]
        else:
            aligned = display_data
        arr = aligned.to_numpy()
    else:
        arr = np.asarray(display_data)
    if arr.shape != (expected_rows, len(feature_names)):
        raise ValueError(
            f"display_data shape {arr.shape} does not match SHAP matrix shape "
            f"({expected_rows}, {len(feature_names)})."
        )
    return arr


def select_contrastive_student_indices(
    y_true: Union[pd.Series, np.ndarray],
    y_pred_prob: Union[pd.Series, np.ndarray],
    n_per_class: int = 2,
) -> List[Tuple[str, int, str]]:
    """
    Deterministically select up to n_per_class highest-confidence Class 1 students
    and up to n_per_class lowest-probability Class 0 students.
    Gracefully handles classes with fewer than n_per_class (including 0) samples.
    """
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_pred_prob)

    class_1_idxs = np.where(y_true_arr == 1)[0]
    sorted_class_1 = class_1_idxs[np.argsort(-y_prob_arr[class_1_idxs], kind="mergesort")]
    high_perf_idxs = sorted_class_1[:n_per_class]

    class_0_idxs = np.where(y_true_arr == 0)[0]
    sorted_class_0 = class_0_idxs[np.argsort(y_prob_arr[class_0_idxs], kind="mergesort")]
    low_perf_idxs = sorted_class_0[:n_per_class]

    cases: List[Tuple[str, int, str]] = []
    for rank_idx, sample_idx in enumerate(high_perf_idxs, start=1):
        cases.append((
            f"high_performer_case_{rank_idx}",
            int(sample_idx),
            f"Student Profile: High Academic Performer #{rank_idx} (Proficiency >= Level 2)",
        ))
    for rank_idx, sample_idx in enumerate(low_perf_idxs, start=1):
        cases.append((
            f"low_performer_case_{rank_idx}",
            int(sample_idx),
            f"Student Profile: Low Academic Performer #{rank_idx} (Academic Risk < Level 2)",
        ))
    return cases


def _log_shap_baseline_prior(
    shap_exp: shap.Explanation,
    model_label: str = "Model",
    regime: Optional[str] = None,
) -> None:
    """Log SHAP expected baseline E[f(x)] and explicit class-prior alignment for the explained champion."""
    try:
        base_vals = np.asarray(shap_exp.base_values, dtype=np.float64)
        mean_base = float(np.mean(base_vals))
    except Exception:
        return

    reg_norm = str(regime).strip().lower() if regime else ""
    if reg_norm == "unbalanced":
        prior_note = "Unbalanced regime (E[f(x)] aligned with true ~33.1% Class-1 prior)"
    elif reg_norm == "balanced":
        prior_note = "TabRep Balanced regime (E[f(x)] shifted toward ~50.0% balanced training prior)"
    else:
        prior_note = f"regime={regime or 'unspecified'}"

    if 0.0 <= mean_base <= 1.0:
        logger.info(
            f"[SHAP Baseline | {model_label}] E[f(x)]={mean_base:.4f} (probability scale) | {prior_note}"
        )
    else:
        p_base = float(1.0 / (1.0 + np.exp(-np.clip(mean_base, -50.0, 50.0))))
        logger.info(
            f"[SHAP Baseline | {model_label}] E[f(x)]={mean_base:+.4f} log-odds (sigmoid={p_base:.4f}) | {prior_note}"
        )


def compute_shap_explanations(
    model,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: Optional[List[str]] = None,
    display_data: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    model_label: str = "TreeModel",
    regime: Optional[str] = None,
) -> Tuple[shap.TreeExplainer, shap.Explanation]:
    """
    Computes SHAP explanations using TreeExplainer for tree-based models (XGBoost, LightGBM, RF).

    Args:
        model: Trained tree-based model (e.g. XGBClassifier).
        X: Evaluation feature matrix (pd.DataFrame or np.ndarray).
        feature_names: Optional list of column names if X is np.ndarray.
        display_data: Optional unscaled/unencoded feature matrix aligned to X for human-readable
            waterfall plot feature labels.
        model_label: Display label used in E[f(x)] baseline logging.
        regime: Optional training regime ('unbalanced' or 'balanced') for prior-alignment logging.

    Returns:
        Tuple of (explainer, shap_values Explanation object).
    """
    X_df = _to_feature_dataframe(X, feature_names=feature_names)
    disp_arr = _align_display_data(display_data, list(X_df.columns), len(X_df))

    logger.info(f"Initializing SHAP TreeExplainer on {X_df.shape[0]} samples with {X_df.shape[1]} features...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_df)

    if len(shap_values.shape) == 3 and shap_values.shape[-1] == 2:
        shap_values = shap_values[:, :, 1]

    if disp_arr is not None:
        shap_values.display_data = disp_arr

    _log_shap_baseline_prior(shap_values, model_label=model_label, regime=regime)
    logger.info(f"SHAP explanations computed successfully (shape: {shap_values.shape}).")
    return explainer, shap_values


def compute_permutation_shap_explanations(
    model,
    X_background: Union[pd.DataFrame, np.ndarray],
    X_eval: Union[pd.DataFrame, np.ndarray],
    y_eval: Optional[Union[pd.Series, np.ndarray]] = None,
    y_pred_prob: Optional[Union[pd.Series, np.ndarray]] = None,
    display_data: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    feature_names: Optional[List[str]] = None,
    background_samples: int = 50,
    eval_samples: int = 120,
    max_evals: int = 601,
    waterfall_max_evals: int = 2001,
    batch_size: int = 512,
    random_state: int = 42,
    cache_path: Optional[Union[str, Path]] = None,
    force: bool = False,
    model_label: str = "TabPFNv3",
    regime: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Opt-in cached two-tier PermutationExplainer for model-agnostic explanations (e.g., TabPFNv3):
      - Tier 1 (Global): Stratified eval subsample (eval_samples) against background_samples
        at max_evals for beeswarm, bar importance, and TreeSHAP rank concordance.
      - Tier 2 (Waterfalls): High-precision explanation (waterfall_max_evals) strictly on the
        <= 4 contrastive student archetypes selected from the full evaluation cohort.
    """
    X_bg_df = _to_feature_dataframe(X_background, feature_names=feature_names)
    X_eval_df = _to_feature_dataframe(X_eval, feature_names=list(X_bg_df.columns))
    cols = list(X_eval_df.columns)
    n_features = len(cols)

    disp_full = _align_display_data(display_data, cols, len(X_eval_df))
    eff_bg = min(int(background_samples), len(X_bg_df))
    eff_eval = min(int(eval_samples), len(X_eval_df))
    min_req_evals = 2 * n_features + 1
    eff_global_evals = max(int(max_evals), min_req_evals)
    eff_wf_evals = max(int(waterfall_max_evals), min_req_evals)
    eff_batch = max(1, int(batch_size))

    rng = np.random.RandomState(int(random_state))
    if eff_eval == len(X_eval_df):
        eval_indices = np.arange(len(X_eval_df), dtype=int)
    elif y_eval is not None:
        y_arr = np.asarray(y_eval, dtype=int)
        _, cls_counts = np.unique(y_arr, return_counts=True)
        if len(cls_counts) >= 2 and int(cls_counts.min()) >= 2:
            from sklearn.model_selection import StratifiedShuffleSplit

            sss = StratifiedShuffleSplit(n_splits=1, train_size=eff_eval, random_state=int(random_state))
            eval_indices, _ = next(sss.split(np.zeros(len(y_arr)), y_arr))
            eval_indices = np.sort(eval_indices.astype(int))
        else:
            eval_indices = np.sort(rng.choice(len(X_eval_df), size=eff_eval, replace=False).astype(int))
    else:
        eval_indices = np.sort(rng.choice(len(X_eval_df), size=eff_eval, replace=False).astype(int))

    waterfall_cases: List[Tuple[str, int, str]] = []
    if y_eval is not None and y_pred_prob is not None:
        waterfall_cases = select_contrastive_student_indices(y_eval, y_pred_prob, n_per_class=2)

    fp_payload = {
        "n_features": n_features,
        "feature_names": cols,
        "n_eval_total": len(X_eval_df),
        "background_samples": eff_bg,
        "eval_samples": eff_eval,
        "max_evals": eff_global_evals,
        "waterfall_max_evals": eff_wf_evals,
        "random_state": int(random_state),
        "eval_indices_sha": hashlib.sha256(eval_indices.tobytes()).hexdigest()[:16],
        "waterfall_sample_idxs": [c[1] for c in waterfall_cases],
    }
    fp_str = json.dumps(fp_payload, sort_keys=True)

    if cache_path is not None and not force:
        cpath = Path(cache_path)
        if cpath.exists():
            try:
                with np.load(cpath, allow_pickle=False) as cached:
                    cached_fp = str(cached["fingerprint"].item())
                    if cached_fp == fp_str:
                        global_exp = shap.Explanation(
                            values=cached["global_values"],
                            base_values=cached["global_base_values"],
                            data=cached["global_data"],
                            display_data=disp_full[eval_indices] if disp_full is not None else None,
                            feature_names=cols,
                        )
                        wf_exp: Optional[shap.Explanation] = None
                        if "wf_values" in cached and len(waterfall_cases) > 0:
                            wf_idxs = [c[1] for c in waterfall_cases]
                            wf_exp = shap.Explanation(
                                values=cached["wf_values"],
                                base_values=cached["wf_base_values"],
                                data=cached["wf_data"],
                                display_data=disp_full[wf_idxs] if disp_full is not None else None,
                                feature_names=cols,
                            )
                        logger.info(f"Loaded cached PermutationExplainer SHAP attributions from: {cpath}")
                        _log_shap_baseline_prior(global_exp, model_label=model_label, regime=regime)
                        return {
                            "global_explanation": global_exp,
                            "eval_indices": eval_indices,
                            "waterfall_explanation": wf_exp,
                            "waterfall_cases": waterfall_cases,
                            "from_cache": True,
                        }
            except Exception as exc:
                logger.warning(f"Failed to load SHAP cache at {cpath} ({exc}); recomputing.")

    bg_indices = np.sort(rng.choice(len(X_bg_df), size=eff_bg, replace=False).astype(int))
    bg_arr = X_bg_df.iloc[bg_indices].to_numpy(dtype=np.float32)
    eval_sub_arr = X_eval_df.iloc[eval_indices].to_numpy(dtype=np.float32)

    progress_state = {"rows": 0, "t0": time.monotonic(), "last_log": time.monotonic()}

    def _batched_predict_proba_class1(X_mat: np.ndarray) -> np.ndarray:
        arr32 = np.asarray(X_mat, dtype=np.float32)
        if arr32.ndim == 1:
            arr32 = arr32.reshape(1, -1)
        if len(arr32) <= eff_batch:
            out = np.asarray(model.predict_proba(arr32), dtype=np.float64)[:, 1]
        else:
            parts = [
                np.asarray(model.predict_proba(arr32[s : s + eff_batch]), dtype=np.float64)[:, 1]
                for s in range(0, len(arr32), eff_batch)
            ]
            out = np.concatenate(parts, axis=0)
        progress_state["rows"] += len(arr32)
        now = time.monotonic()
        if now - progress_state["last_log"] >= 30.0:
            elapsed = max(now - progress_state["t0"], 1e-6)
            logger.info(
                f"PermutationExplainer progress: {progress_state['rows']:,} masked rows scored "
                f"({elapsed:.0f}s elapsed, {progress_state['rows'] / elapsed:.1f} rows/s)"
            )
            progress_state["last_log"] = now
        return out

    logger.info(
        f"Running Tier-1 PermutationExplainer (N_eval={eff_eval}, N_bg={eff_bg}, "
        f"max_evals={eff_global_evals}, batch_size={eff_batch})..."
    )
    explainer = shap.PermutationExplainer(
        _batched_predict_proba_class1,
        bg_arr,
        feature_names=cols,
        seed=int(random_state),
    )
    global_exp = explainer(eval_sub_arr, max_evals=eff_global_evals, silent=True)
    if disp_full is not None:
        global_exp.display_data = disp_full[eval_indices]
    _log_shap_baseline_prior(global_exp, model_label=model_label, regime=regime)

    wf_exp = None
    if waterfall_cases:
        wf_idxs = [c[1] for c in waterfall_cases]
        wf_arr = X_eval_df.iloc[wf_idxs].to_numpy(dtype=np.float32)
        logger.info(
            f"Running Tier-2 High-Precision PermutationExplainer on {len(wf_idxs)} contrastive "
            f"cases (max_evals={eff_wf_evals})..."
        )
        wf_exp = explainer(wf_arr, max_evals=eff_wf_evals, silent=True)
        if disp_full is not None:
            wf_exp.display_data = disp_full[wf_idxs]

    if cache_path is not None:
        cpath = Path(cache_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = cpath.with_name(cpath.stem + ".tmp.npz")
        save_dict: Dict[str, Any] = {
            "fingerprint": np.array(fp_str),
            "global_values": np.asarray(global_exp.values, dtype=np.float32),
            "global_base_values": np.asarray(global_exp.base_values, dtype=np.float32),
            "global_data": np.asarray(global_exp.data, dtype=np.float32),
            "eval_indices": eval_indices,
        }
        if wf_exp is not None:
            save_dict["wf_values"] = np.asarray(wf_exp.values, dtype=np.float32)
            save_dict["wf_base_values"] = np.asarray(wf_exp.base_values, dtype=np.float32)
            save_dict["wf_data"] = np.asarray(wf_exp.data, dtype=np.float32)
        np.savez_compressed(tmp_npz, **save_dict)
        os.replace(tmp_npz, cpath)
        logger.info(f"Saved PermutationExplainer SHAP cache to: {cpath}")

    return {
        "global_explanation": global_exp,
        "eval_indices": eval_indices,
        "waterfall_explanation": wf_exp,
        "waterfall_cases": waterfall_cases,
        "from_cache": False,
    }


def compute_shap_rank_concordance(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    model_a_name: str = "TreeSHAP",
    model_b_name: str = "TabPFNv3_PermutationSHAP",
    top_k_values: Tuple[int, ...] = (10, 20),
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute cross-model global SHAP importance rank concordance (Spearman rho, Kendall tau,
    and Top-k Jaccard/overlap) between two SHAP Explanation objects.
    """
    feats_a = list(shap_a.feature_names) if shap_a.feature_names is not None else [
        f"feat_{i}" for i in range(shap_a.values.shape[1])
    ]
    feats_b = list(shap_b.feature_names) if shap_b.feature_names is not None else [
        f"feat_{i}" for i in range(shap_b.values.shape[1])
    ]

    imp_a = pd.Series(np.mean(np.abs(np.asarray(shap_a.values, dtype=np.float64)), axis=0), index=feats_a)
    imp_b = pd.Series(np.mean(np.abs(np.asarray(shap_b.values, dtype=np.float64)), axis=0), index=feats_b)

    shared_feats = [f for f in feats_a if f in imp_b.index]
    if len(shared_feats) < 2:
        raise ValueError(
            f"compute_shap_rank_concordance requires >= 2 shared features; found {len(shared_feats)}."
        )

    sa = imp_a.loc[shared_feats]
    sb = imp_b.loc[shared_feats]
    rank_a = sa.rank(ascending=False, method="average")
    rank_b = sb.rank(ascending=False, method="average")

    spearman_res = stats.spearmanr(sa.values, sb.values)
    kendall_res = stats.kendalltau(sa.values, sb.values)

    summary: Dict[str, Any] = {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "n_shared_features": len(shared_feats),
        "spearman_rho": float(spearman_res.statistic),
        "spearman_pvalue": float(spearman_res.pvalue),
        "kendall_tau": float(kendall_res.statistic),
        "kendall_pvalue": float(kendall_res.pvalue),
    }

    for k in top_k_values:
        k_eff = min(int(k), len(shared_feats))
        top_a = set(sa.nlargest(k_eff).index)
        top_b = set(sb.nlargest(k_eff).index)
        inter = len(top_a & top_b)
        union = len(top_a | top_b)
        summary[f"top{k}_overlap"] = int(inter)
        summary[f"top{k}_jaccard"] = float(inter / union) if union > 0 else 0.0

    concordance_df = pd.DataFrame({
        "feature": shared_feats,
        f"mean_abs_shap_{model_a_name}": sa.values,
        f"rank_{model_a_name}": rank_a.values,
        f"mean_abs_shap_{model_b_name}": sb.values,
        f"rank_{model_b_name}": rank_b.values,
        "rank_diff": (rank_a - rank_b).values,
        "abs_rank_diff": np.abs((rank_a - rank_b).values),
        "spearman_rho": summary["spearman_rho"],
        "spearman_pvalue": summary["spearman_pvalue"],
        "kendall_tau": summary["kendall_tau"],
        "kendall_pvalue": summary["kendall_pvalue"],
    })
    concordance_df["mean_rank"] = 0.5 * (
        concordance_df[f"rank_{model_a_name}"] + concordance_df[f"rank_{model_b_name}"]
    )
    concordance_df = concordance_df.sort_values("mean_rank", ascending=True).reset_index(drop=True)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        concordance_df.to_csv(out_file, index=False)
        logger.info(
            f"Saved SHAP rank concordance ({model_a_name} vs {model_b_name}: "
            f"Spearman rho={summary['spearman_rho']:.3f}, Kendall tau={summary['kendall_tau']:.3f}) "
            f"to: {out_file}"
        )

    return concordance_df, summary


def plot_shap_summary(
    shap_values: shap.Explanation,
    max_display: int = 15,
    output_path: str = "outputs/figures/shap_summary_beeswarm.png",
    title: str = "SHAP Beeswarm Plot - Academic Performance Drivers",
) -> Path:
    """
    Plots a SHAP beeswarm plot displaying both feature importance and directional effect.
    High feature values are colored red; low values are colored blue.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8), dpi=300)
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved SHAP beeswarm plot to {out_file}")
    return out_file


def plot_shap_global_importance(
    shap_values: shap.Explanation,
    max_display: int = 15,
    output_path: str = "outputs/figures/shap_importance_bar.png",
    title: str = "Global Feature Importance (Mean |SHAP Value|)",
) -> Path:
    """
    Plots a standard global feature importance bar chart based on mean absolute SHAP values.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 7), dpi=300)
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()

    logger.info(f"Saved SHAP importance bar plot to {out_file}")
    return out_file


def plot_shap_waterfall_cases(
    shap_values: shap.Explanation,
    y_true: Union[pd.Series, np.ndarray],
    y_pred_prob: Union[pd.Series, np.ndarray],
    output_dir: str = "outputs/figures",
    max_display: int = 12,
    filename_prefix: str = "shap_waterfall_",
    cases_override: Optional[List[Tuple[str, int, str]]] = None,
) -> Dict[str, Path]:
    """
    Generates waterfall explanation plots for up to 4 contrastive student archetypes:
    - Up to 2 High Performers (Class 1, highest predicted probability)
    - Up to 2 Low Performers (Class 0, lowest predicted probability / at academic risk)
    Gracefully handles classes with < 2 samples without raising IndexError.

    When `cases_override` is provided alongside a pre-sliced `shap_values` whose length matches
    `len(cases_override)`, row `pos` of `shap_values` is plotted while `sample_idx` indexes
    `y_true` and `y_pred_prob`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_pred_prob)

    if cases_override is not None:
        cases = list(cases_override)
        use_positional = len(shap_values) == len(cases) and len(shap_values) != len(y_true_arr)
    else:
        cases = select_contrastive_student_indices(y_true_arr, y_prob_arr, n_per_class=2)
        use_positional = False

    if not cases:
        logger.warning("No contrastive student cases available for SHAP waterfall plots.")
        return {}

    saved_paths: Dict[str, Path] = {}
    for pos, (case_id, sample_idx, case_title) in enumerate(cases):
        out_file = out_dir / f"{filename_prefix}{case_id}.png"
        prob_val = float(y_prob_arr[sample_idx])
        actual_val = int(y_true_arr[sample_idx])
        exp_row = shap_values[pos] if use_positional else shap_values[sample_idx]

        plt.figure(figsize=(9, 6), dpi=300)
        shap.plots.waterfall(exp_row, max_display=max_display, show=False)
        plt.title(
            f"{case_title}\n[Actual Class: {actual_val} | P(High Performance) = {prob_val:.3f}]",
            fontsize=11,
            fontweight="bold",
            pad=14,
        )
        plt.tight_layout()
        plt.savefig(out_file, bbox_inches="tight", dpi=300)
        plt.close()

        saved_paths[case_id] = out_file
        logger.info(f"Saved {case_id} waterfall plot to {out_file}")

    return saved_paths
