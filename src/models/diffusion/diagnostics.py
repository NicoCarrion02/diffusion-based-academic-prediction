"""
Automated Tabular Distribution Audit and Diagnostics Module.
Computes statistical fidelity metrics:
- Marginal statistics (Mean, Std, Min, Max, Quantiles) for numerical features
- Kolmogorov-Smirnov (KS) statistic & 1-Wasserstein distance for numerical features
- Total Variation Distance (TVD) for nominal categorical features (kept strictly separate from KS)
- Empirical support boundary check (noting that 0.00% OOB on continuous features is structurally
  enforced by QuantileTransformer.inverse_transform() quantile clipping)
- Pairwise Pearson correlation structure preservation strictly on numerical features
- Full-reference chunked mixed nearest-neighbor distance (standardized numerical Euclidean +
  nominal Hamming mismatch count) against 100% of real_df for memorization auditing
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

_FEATURE_METRICS_COLUMNS = [
    "feature",
    "feature_type",
    "real_mean",
    "synth_mean",
    "mean_diff",
    "real_std",
    "synth_std",
    "std_diff",
    "real_min",
    "synth_min",
    "real_max",
    "synth_max",
    "oob_pct",
    "ks_stat",
    "ks_pvalue",
    "wasserstein",
    "quantile_rmse",
    "tv_dist",
]


def _empty_feature_record(col: str, feature_type: str) -> Dict[str, Any]:
    """Return a schema-complete all-NaN record for empty or all-NaN columns."""
    rec: Dict[str, Any] = {k: np.nan for k in _FEATURE_METRICS_COLUMNS}
    rec["feature"] = col
    rec["feature_type"] = feature_type
    return rec


def compute_distribution_metrics(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute per-feature and multivariate distribution diagnostics, keeping continuous/discrete
    numerical metrics (KS, 1-Wasserstein, Quantile RMSE) strictly separated from nominal
    categorical Total Variation Distance (TVD).
    """
    if feature_names is None:
        feature_names = [c for c in real_df.columns if c in synth_df.columns and c not in ["target", "is_synthetic"]]

    per_feature_records = []

    for col in feature_names:
        is_num = bool(
            np.issubdtype(real_df[col].dtype, np.number)
            and np.issubdtype(synth_df[col].dtype, np.number)
        )
        r_vals = real_df[col].dropna().values
        s_vals = synth_df[col].dropna().values

        if len(r_vals) == 0 or len(s_vals) == 0:
            logger.warning(
                f"Column '{col}' has no non-null values in real ({len(r_vals)}) or synthetic "
                f"({len(s_vals)}) data; emitting NaN diagnostic metrics."
            )
            per_feature_records.append(_empty_feature_record(col, "numerical" if is_num else "nominal"))
            continue

        if is_num:
            r_min, r_max = float(np.min(r_vals)), float(np.max(r_vals))
            s_min, s_max = float(np.min(s_vals)), float(np.max(s_vals))
            r_mean, s_mean = float(np.mean(r_vals)), float(np.mean(s_vals))
            r_std, s_std = float(np.std(r_vals)), float(np.std(s_vals))

            tol = 1e-5
            oob = float(np.mean((s_vals < r_min - tol) | (s_vals > r_max + tol)) * 100.0)

            ks_res = ks_2samp(r_vals, s_vals)
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)

            wd = float(wasserstein_distance(r_vals, s_vals))

            q_levels = [0.10, 0.25, 0.50, 0.75, 0.90]
            r_quantiles = np.quantile(r_vals, q_levels)
            s_quantiles = np.quantile(s_vals, q_levels)
            q_rmse = float(np.sqrt(np.mean((r_quantiles - s_quantiles) ** 2)))

            per_feature_records.append({
                "feature": col,
                "feature_type": "numerical",
                "real_mean": r_mean,
                "synth_mean": s_mean,
                "mean_diff": abs(r_mean - s_mean),
                "real_std": r_std,
                "synth_std": s_std,
                "std_diff": abs(r_std - s_std),
                "real_min": r_min,
                "synth_min": s_min,
                "real_max": r_max,
                "synth_max": s_max,
                "oob_pct": oob,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pval,
                "wasserstein": wd,
                "quantile_rmse": q_rmse,
                "tv_dist": np.nan,
            })
        else:
            r_counts = pd.Series(r_vals).value_counts(normalize=True)
            s_counts = pd.Series(s_vals).value_counts(normalize=True)
            all_cats = list(set(r_counts.index).union(set(s_counts.index)))
            tv_dist = 0.5 * sum(abs(r_counts.get(c, 0.0) - s_counts.get(c, 0.0)) for c in all_cats)
            rec = _empty_feature_record(col, "nominal")
            rec["tv_dist"] = float(tv_dist)
            per_feature_records.append(rec)

    feature_metrics_df = pd.DataFrame(per_feature_records, columns=_FEATURE_METRICS_COLUMNS)

    # Pairwise Pearson correlation difference computed strictly on numerical features
    num_cols = [
        c for c in feature_names
        if np.issubdtype(real_df[c].dtype, np.number) and np.issubdtype(synth_df[c].dtype, np.number)
    ]
    nom_cols = [c for c in feature_names if c not in num_cols]

    if len(num_cols) > 1 and len(real_df) > 1 and len(synth_df) > 1:
        r_corr = real_df[num_cols].corr().fillna(0.0).values
        s_corr = synth_df[num_cols].corr().fillna(0.0).values
        corr_frobenius = float(np.linalg.norm(r_corr - s_corr, "fro") / len(num_cols))
        corr_mae = float(np.mean(np.abs(r_corr - s_corr)))
    else:
        corr_frobenius = 0.0
        corr_mae = 0.0

    # Full-reference chunked mixed nearest-neighbor distance for memorization audit
    # (standardized mean-imputed numerical sqeuclidean + nominal Hamming mismatch count
    # evaluated against 100% of real_df)
    if len(real_df) > 0 and len(synth_df) > 0 and (len(num_cols) > 0 or len(nom_cols) > 0):
        real_num_scaled: Optional[np.ndarray] = None
        synth_num_scaled: Optional[np.ndarray] = None
        if len(num_cols) > 0:
            real_num_df = real_df[num_cols].apply(pd.to_numeric, errors="coerce")
            synth_num_df = synth_df[num_cols].apply(pd.to_numeric, errors="coerce")
            col_means = real_num_df.mean().fillna(0.0)
            real_num_arr = real_num_df.fillna(col_means).to_numpy(dtype=np.float64)
            synth_num_arr = synth_num_df.fillna(col_means).to_numpy(dtype=np.float64)
            scaler = StandardScaler()
            real_num_scaled = scaler.fit_transform(real_num_arr)
            synth_num_scaled = scaler.transform(synth_num_arr)

        real_nom_arr: Optional[np.ndarray] = None
        synth_nom_arr: Optional[np.ndarray] = None
        if len(nom_cols) > 0:
            n_real = len(real_df)
            n_synth = len(synth_df)
            real_nom_arr = np.empty((n_real, len(nom_cols)), dtype=np.int32)
            synth_nom_arr = np.empty((n_synth, len(nom_cols)), dtype=np.int32)
            for idx, col in enumerate(nom_cols):
                r_str = real_df[col].fillna("MISSING").astype(str)
                s_str = synth_df[col].fillna("MISSING").astype(str)
                codes, _ = pd.factorize(pd.concat([r_str, s_str], ignore_index=True), sort=False)
                real_nom_arr[:, idx] = codes[:n_real]
                synth_nom_arr[:, idx] = codes[n_real:]

        chunk_size = 512
        n_synth_total = len(synth_df)
        n_real_total = len(real_df)
        min_dists = np.empty(n_synth_total, dtype=np.float64)
        for start in range(0, n_synth_total, chunk_size):
            end = min(start + chunk_size, n_synth_total)
            sq_dists = np.zeros((end - start, n_real_total), dtype=np.float64)
            if real_num_scaled is not None and synth_num_scaled is not None:
                sq_dists += cdist(synth_num_scaled[start:end], real_num_scaled, metric="sqeuclidean")
            if real_nom_arr is not None and synth_nom_arr is not None:
                sq_dists += cdist(synth_nom_arr[start:end], real_nom_arr, metric="hamming") * len(nom_cols)
            min_dists[start:end] = np.sqrt(np.maximum(np.min(sq_dists, axis=1), 0.0))

        exact_copy_rate = float(np.mean(min_dists < 1e-5) * 100.0)
        avg_min_distance = float(np.mean(min_dists))
    else:
        exact_copy_rate = 0.0
        avg_min_distance = 0.0

    ks_series = feature_metrics_df["ks_stat"].dropna()
    tvd_series = feature_metrics_df["tv_dist"].dropna()
    wd_series = feature_metrics_df["wasserstein"].dropna()
    oob_series = feature_metrics_df["oob_pct"].dropna()
    mean_diff_series = feature_metrics_df["mean_diff"].dropna()
    std_diff_series = feature_metrics_df["std_diff"].dropna()

    mean_ks_num = float(ks_series.mean()) if len(ks_series) > 0 else 0.0
    median_ks_num = float(ks_series.median()) if len(ks_series) > 0 else 0.0
    mean_tvd_nom = float(tvd_series.mean()) if len(tvd_series) > 0 else 0.0
    median_tvd_nom = float(tvd_series.median()) if len(tvd_series) > 0 else 0.0

    summary_dict = {
        "mean_ks_numerical": mean_ks_num,
        "median_ks_numerical": median_ks_num,
        "mean_tvd_nominal": mean_tvd_nom,
        "median_tvd_nominal": median_tvd_nom,
        "mean_ks_stat": mean_ks_num,
        "median_ks_stat": median_ks_num,
        "mean_wasserstein": float(wd_series.mean()) if len(wd_series) > 0 else 0.0,
        "mean_oob_pct": float(oob_series.mean()) if len(oob_series) > 0 else 0.0,
        "max_oob_pct": float(oob_series.max()) if len(oob_series) > 0 else 0.0,
        "mean_mean_diff": float(mean_diff_series.mean()) if len(mean_diff_series) > 0 else 0.0,
        "mean_std_diff": float(std_diff_series.mean()) if len(std_diff_series) > 0 else 0.0,
        "corr_matrix_mae": corr_mae,
        "corr_matrix_frobenius": corr_frobenius,
        "exact_copy_rate_pct": exact_copy_rate,
        "avg_min_distance_to_real": avg_min_distance,
    }

    return feature_metrics_df, summary_dict


def plot_distribution_audit(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    feature_metrics_df: pd.DataFrame,
    output_path: str = "outputs/figures/tabrep_distribution_audit.png",
    key_features: Optional[List[str]] = None,
):
    """
    Generate and save a publication-quality distribution audit figure.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    num_metrics_df = feature_metrics_df[feature_metrics_df["ks_stat"].notna()].copy()

    if key_features is None:
        default_candidates = ["ESCS", "HOMEPOS", "HISEI", "BMMJ1"]
        key_features = [f for f in default_candidates if f in real_df.columns and f in synth_df.columns]
        if len(key_features) < 4:
            available_feats = num_metrics_df.sort_values(by="ks_stat")["feature"].tolist()
            for feat in available_feats:
                if feat not in key_features and feat in real_df.columns and feat in synth_df.columns:
                    key_features.append(feat)
                if len(key_features) >= 4:
                    break
    key_features = [f for f in key_features if f in real_df.columns and f in synth_df.columns]

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.32)

    palette = {"Real Class 1": "#2b5c8f", "Synthetic TabRep": "#d95f02"}
    for idx, feat in enumerate(key_features[:4]):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        sns.kdeplot(real_df[feat], label="Real Class 1", ax=ax, color=palette["Real Class 1"], lw=2.2, fill=True, alpha=0.15)
        sns.kdeplot(synth_df[feat], label="Synthetic TabRep", ax=ax, color=palette["Synthetic TabRep"], lw=2.2, fill=True, alpha=0.15)
        ax.set_title(f"Marginal Density: {feat}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Feature Value", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

    ax_ks = fig.add_subplot(gs[0:2, 2])
    ks_vals = num_metrics_df["ks_stat"].dropna()
    sns.histplot(ks_vals, kde=True, ax=ax_ks, color="#7570b3", bins=18)
    mean_ks = float(ks_vals.mean()) if len(ks_vals) > 0 else 0.0
    ax_ks.axvline(mean_ks, color="red", linestyle="--", lw=2, label=f"Mean Numerical KS = {mean_ks:.3f}")
    if "tv_dist" in feature_metrics_df.columns and feature_metrics_df["tv_dist"].notna().any():
        mean_tvd = float(feature_metrics_df["tv_dist"].dropna().mean())
        ax_ks.axvline(mean_tvd, color="#d95f02", linestyle=":", lw=2, label=f"Mean Nominal TVD = {mean_tvd:.3f} (n={int(feature_metrics_df['tv_dist'].notna().sum())})")
    ax_ks.set_title(f"Numerical KS Distribution (n = {len(ks_vals)} Features)", fontsize=12, fontweight="bold")
    ax_ks.set_xlabel("Kolmogorov-Smirnov Statistic", fontsize=10)
    ax_ks.set_ylabel("Feature Count", fontsize=10)
    ax_ks.legend(loc="upper right", frameon=True)
    ax_ks.grid(True, linestyle="--", alpha=0.5)

    ax_qq = fig.add_subplot(gs[2, 0])
    qq_candidates = list(key_features) + [
        f for f in num_metrics_df["feature"].tolist() if f not in key_features
    ]
    qq_feature: Optional[str] = None
    for cand in qq_candidates:
        if (
            cand in real_df.columns
            and cand in synth_df.columns
            and np.issubdtype(real_df[cand].dtype, np.number)
            and np.issubdtype(synth_df[cand].dtype, np.number)
            and real_df[cand].notna().any()
            and synth_df[cand].notna().any()
        ):
            qq_feature = cand
            break

    if qq_feature is not None:
        q_vals = np.linspace(0.01, 0.99, 100)
        r_q = np.quantile(real_df[qq_feature].dropna(), q_vals)
        s_q = np.quantile(synth_df[qq_feature].dropna(), q_vals)
        ax_qq.scatter(r_q, s_q, color="#1b9e77", alpha=0.7, edgecolors="none", s=30)
        min_val = min(r_q.min(), s_q.min())
        max_val = max(r_q.max(), s_q.max())
        ax_qq.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.5, label="Identity (x = y)")
        ax_qq.set_title(f"Q-Q Plot: {qq_feature}", fontsize=12, fontweight="bold")
        ax_qq.set_xlabel("Real Quantiles", fontsize=10)
        ax_qq.set_ylabel("Synthetic Quantiles", fontsize=10)
        ax_qq.legend(loc="upper left", frameon=True)
        ax_qq.grid(True, linestyle="--", alpha=0.5)
    else:
        ax_qq.text(
            0.5,
            0.5,
            "No numerical features\navailable for Q-Q plot",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax_qq.transAxes,
        )
        ax_qq.set_title("Q-Q Plot: N/A", fontsize=12, fontweight="bold")
        ax_qq.set_xticks([])
        ax_qq.set_yticks([])

    ax_tvd = fig.add_subplot(gs[2, 1])
    nom_metrics_df = (
        feature_metrics_df[feature_metrics_df["tv_dist"].notna()].copy()
        if "tv_dist" in feature_metrics_df.columns
        else pd.DataFrame(columns=_FEATURE_METRICS_COLUMNS)
    )
    if len(nom_metrics_df) > 0:
        nom_sorted = nom_metrics_df.sort_values(by="tv_dist", ascending=False)
        top_nom = nom_sorted.head(15).iloc[::-1]
        ax_tvd.barh(top_nom["feature"], top_nom["tv_dist"], color="#d95f02", alpha=0.85)
        mean_tvd = float(nom_metrics_df["tv_dist"].mean())
        ax_tvd.axvline(mean_tvd, color="black", linestyle="--", lw=1.8, label=f"Mean TVD = {mean_tvd:.3f}")
        title_suffix = (
            f"Top {len(top_nom)} of {len(nom_metrics_df)}"
            if len(nom_metrics_df) > len(top_nom)
            else f"n = {len(nom_metrics_df)}"
        )
        ax_tvd.set_title(f"Nominal TVD Audit ({title_suffix})", fontsize=12, fontweight="bold")
        ax_tvd.set_xlabel("Total Variation Distance (TVD)", fontsize=10)
        ax_tvd.set_ylabel("Nominal Feature", fontsize=10)
        ax_tvd.tick_params(axis="y", labelsize=8)
        ax_tvd.legend(loc="lower right", frameon=True)
        ax_tvd.grid(True, axis="x", linestyle="--", alpha=0.5)
    else:
        oob_vals = num_metrics_df["oob_pct"].dropna()
        sns.histplot(oob_vals, ax=ax_tvd, color="#e7298a", bins=20)
        mean_oob = float(oob_vals.mean()) if len(oob_vals) > 0 else 0.0
        ax_tvd.axvline(mean_oob, color="black", linestyle="--", lw=1.8, label=f"Mean OOB = {mean_oob:.1f}% (No Nominal Cols)")
        ax_tvd.set_title("Numerical Support Bounds (No Nominal Features)", fontsize=12, fontweight="bold")
        ax_tvd.set_xlabel("Percentage of Samples Outside [Min, Max]", fontsize=10)
        ax_tvd.set_ylabel("Feature Count", fontsize=10)
        ax_tvd.legend(loc="upper right", frameon=True)
        ax_tvd.grid(True, linestyle="--", alpha=0.5)

    ax_corr = fig.add_subplot(gs[2, 2])
    valid_num_cols = [
        f for f in num_metrics_df["feature"].tolist()
        if f in real_df.columns
        and f in synth_df.columns
        and np.issubdtype(real_df[f].dtype, np.number)
        and np.issubdtype(synth_df[f].dtype, np.number)
    ]
    if len(valid_num_cols) >= 2:
        real_corr_full = real_df[valid_num_cols].corr().fillna(0.0).abs().to_numpy(dtype=np.float64)
        np.fill_diagonal(real_corr_full, 0.0)
        corr_energy = real_corr_full.sum(axis=1) / max(len(valid_num_cols) - 1, 1)
        top_idx = np.argsort(-corr_energy, kind="mergesort")[:10]
        sub_feats = [valid_num_cols[int(i)] for i in top_idx]
        r_c = real_df[sub_feats].corr().fillna(0.0).values
        s_c = synth_df[sub_feats].corr().fillna(0.0).values
        diff_df = pd.DataFrame(np.abs(r_c - s_c), index=sub_feats, columns=sub_feats)
    else:
        diff_df = pd.DataFrame(np.zeros((1, 1)))
    sns.heatmap(
        diff_df,
        ax=ax_corr,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=0.25,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "|Real - Synth| Corr"},
    )
    ax_corr.set_title("Correlation Abs. Error (Top 10 Correlated)", fontsize=12, fontweight="bold")
    ax_corr.tick_params(axis="x", rotation=45, labelsize=8)
    ax_corr.tick_params(axis="y", rotation=0, labelsize=8)

    plt.suptitle("TabRep Generative Pipeline Quality Audit", fontsize=16, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.94, bottom=0.08, left=0.07, right=0.97, hspace=0.38, wspace=0.30)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved distribution audit figure to: {output_path}")


def assert_synthetic_validity(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    max_mean_oob: float = 12.0,
    max_mean_ks: float = 0.35,
    precomputed_summary: Optional[Dict[str, Any]] = None,
):
    """
    Quality gate: Validates that synthetic data adheres to statistical bounds.
    Raises ValueError if generation failed or produced pathological values.
    """
    # 1. Null and Infinite checks
    if synth_df.isna().sum().sum() > 0:
        raise ValueError("Synthetic generation produced NaN values!")
    if np.isinf(synth_df.select_dtypes(include=[np.number]).values).sum() > 0:
        raise ValueError("Synthetic generation produced Infinite values!")

    if precomputed_summary is not None:
        summary = precomputed_summary
    else:
        _, summary = compute_distribution_metrics(real_df, synth_df)

    mean_oob = summary["mean_oob_pct"]
    mean_ks = summary["mean_ks_stat"]

    logger.info(
        f"Synthetic Quality Gate Check -> Mean OOB: {mean_oob:.2f}% (Threshold: {max_mean_oob}%), "
        f"Mean KS: {mean_ks:.4f} (Threshold: {max_mean_ks})"
    )

    if mean_oob > max_mean_oob:
        raise ValueError(
            f"Quality Gate Failed: Mean Out-of-Bounds rate ({mean_oob:.2f}%) exceeds tolerance ({max_mean_oob}%). "
            f"Possible distribution collapse or decoder failure."
        )

    if mean_ks > max_mean_ks:
        raise ValueError(
            f"Quality Gate Failed: Mean Kolmogorov-Smirnov statistic ({mean_ks:.4f}) exceeds tolerance ({max_mean_ks}). "
            f"Generated data does not adequately represent training distribution."
        )

    logger.info("Synthetic data PASSED all statistical quality gates.")
