"""
Dataset balancing orchestrator supporting TabRep-Flow minority-class synthesis,
SMOTE/SMOTE-NC, CTGAN, and random oversampling, with automated statistical
quality verification and fingerprinted Parquet caching.

Formulation Note:
Under class imbalance, DatasetBalancer fits generative synthesizers (TabRep-Flow,
CTGAN) exclusively on the real training minority cohort (Class 1) to synthesize
the exact deficit (N_0 - N_1) required for 1:1 class parity without altering real
observations.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .tabrep_adapter import TabRepDiffusionModel
from .diagnostics import compute_distribution_metrics, plot_distribution_audit, assert_synthetic_validity

logger = logging.getLogger(__name__)


class DatasetBalancer:
    def __init__(
        self,
        strategy: str = "tabrep",
        epochs: int = 600,
        batch_size: int = 512,
        lr: float = 0.001,
        weight_decay: float = 5e-4,
        timesteps: int = 50,
        hidden_dims: Optional[List[int]] = None,
        dim_t: int = 1024,
        dropout: float = 0.0,
        activation: str = "relu",
        architecture: str = "tabrep_mlp",
        snap_discrete_levels: bool = True,
        lr_scheduler_factor: float = 0.9,
        lr_scheduler_patience: int = 30,
        solver: str = "heun",
        device: Optional[str] = None,
        random_state: int = 42,
        k_neighbors: int = 5,
        generator_lr: float = 2e-4,
        discriminator_lr: float = 2e-4,
        pac: int = 10,
        enable_gpu: bool = True,
    ):
        self.strategy = strategy.lower()
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.timesteps = timesteps
        self.hidden_dims = hidden_dims if hidden_dims is not None else [1024, 2048, 2048, 1024]
        self.dim_t = dim_t
        self.dropout = dropout
        self.activation = activation
        self.architecture = architecture
        self.snap_discrete_levels = snap_discrete_levels
        self.lr_scheduler_factor = lr_scheduler_factor
        self.lr_scheduler_patience = lr_scheduler_patience
        self.solver = solver
        self.device = device
        self.random_state = random_state
        self.k_neighbors = int(k_neighbors)
        self.generator_lr = float(generator_lr)
        self.discriminator_lr = float(discriminator_lr)
        self.pac = int(pac)
        self.enable_gpu = bool(enable_gpu)
        self.diffusion_model_: Optional[TabRepDiffusionModel] = None

    @staticmethod
    def _cache_sidecar_path(out_file: Path) -> Path:
        return Path(f"{out_file}.meta.json")

    def _build_cache_fingerprint(self, train_df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        counts = train_df[target_col].value_counts().to_dict()
        fp: Dict[str, Any] = {
            "strategy": self.strategy,
            "target_col": target_col,
            "n_rows": int(len(train_df)),
            "class_counts": {str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))},
            "columns": list(train_df.columns),
            "random_state": int(self.random_state),
        }
        if self.strategy == "tabrep":
            fp["params"] = {
                "epochs": int(self.epochs),
                "batch_size": int(self.batch_size),
                "lr": float(self.lr),
                "weight_decay": float(self.weight_decay),
                "timesteps": int(self.timesteps),
                "hidden_dims": [int(h) for h in self.hidden_dims],
                "dim_t": int(self.dim_t),
                "dropout": float(self.dropout),
                "activation": str(self.activation),
                "architecture": str(self.architecture),
                "snap_discrete_levels": bool(self.snap_discrete_levels),
                "lr_scheduler_factor": float(self.lr_scheduler_factor),
                "lr_scheduler_patience": int(self.lr_scheduler_patience),
                "solver": str(self.solver),
            }
        elif self.strategy in ("smote", "smote_nc"):
            fp["params"] = {"k_neighbors": int(self.k_neighbors)}
        elif self.strategy == "ctgan":
            fp["params"] = {
                "epochs": int(self.epochs),
                "batch_size": int(self.batch_size),
                "generator_lr": float(self.generator_lr),
                "discriminator_lr": float(self.discriminator_lr),
                "pac": int(self.pac),
            }
        return fp

    @staticmethod
    def _resolve_nominal_cols(
        features_df: pd.DataFrame,
        categorization: Optional[Any],
        cat_cols: Optional[list],
    ) -> List[str]:
        if categorization is not None:
            return [c for c in categorization.nominal_cols if c in features_df.columns]
        if cat_cols is not None:
            return [c for c in cat_cols if c in features_df.columns]
        return [
            c for c in features_df.columns
            if not np.issubdtype(features_df[c].dtype, np.number)
        ]

    def _append_and_shuffle(
        self,
        train_df: pd.DataFrame,
        synthetic_samples: pd.DataFrame,
        target_col: str,
    ) -> pd.DataFrame:
        syn = synthetic_samples.copy()
        syn[target_col] = 1
        syn["is_synthetic"] = 1

        real = train_df.copy()
        real["is_synthetic"] = 0

        balanced_df = pd.concat([real, syn], axis=0, ignore_index=True)
        return balanced_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

    @staticmethod
    def _validate_balanced_output(
        balanced_df: pd.DataFrame,
        train_df: pd.DataFrame,
        target_col: str,
    ) -> None:
        expected_cols = set(train_df.columns) | {"is_synthetic"}
        actual_cols = set(balanced_df.columns)
        if actual_cols != expected_cols:
            missing = sorted(expected_cols - actual_cols)
            extra = sorted(actual_cols - expected_cols)
            raise ValueError(
                f"Balanced dataset schema mismatch: missing={missing}, extra={extra}"
            )
        if balanced_df.isna().sum().sum() > 0:
            bad_cols = balanced_df.columns[balanced_df.isna().any()].tolist()
            raise ValueError(f"Balanced dataset contains NaN values in columns: {bad_cols[:10]}")
        num_block = balanced_df.select_dtypes(include=[np.number])
        if not num_block.empty and np.isinf(num_block.to_numpy(dtype=np.float64)).any():
            raise ValueError("Balanced dataset contains infinite numerical values.")
        if not set(balanced_df["is_synthetic"].unique()).issubset({0, 1}):
            raise ValueError("Balanced dataset 'is_synthetic' column must contain only {0, 1}.")
        if target_col not in balanced_df.columns or balanced_df[target_col].isna().any():
            raise ValueError(f"Balanced dataset target column '{target_col}' is invalid.")

    def balance_training_data(
        self,
        train_df: pd.DataFrame,
        target_col: str = "target",
        output_path: Optional[str] = "data/processed/train_balanced_tabrep.parquet",
        force: bool = False,
        cat_cols: Optional[list] = None,
        num_cols: Optional[list] = None,
        discrete_cols: Optional[list] = None,
        categorization: Optional[Any] = None,
        save_diagnostics: bool = True,
        diagnostics_table_path: str = "outputs/tables/tabrep_distribution_metrics.csv",
        diagnostics_fig_path: str = "outputs/figures/tabrep_distribution_audit.png",
    ) -> pd.DataFrame:
        """
        Balances the training dataset to a 1:1 ratio.
        Generates synthetic minority instances (Class 1) using the configured strategy.
        """
        expected_fp = self._build_cache_fingerprint(train_df, target_col)

        if output_path is not None:
            out_file = Path(output_path)
            sidecar_path = self._cache_sidecar_path(out_file)
            if out_file.exists() and not force:
                fp_matches = False
                if sidecar_path.exists():
                    try:
                        cached_fp = json.loads(sidecar_path.read_text(encoding="utf-8"))
                        fp_matches = cached_fp == expected_fp
                    except Exception:
                        fp_matches = False
                if fp_matches:
                    cached_df = pd.read_parquet(out_file)
                    expected_cols = set(train_df.columns)
                    cached_cols = set(c for c in cached_df.columns if c != "is_synthetic")
                    if expected_cols == cached_cols:
                        logger.info(
                            f"Loading cached balanced dataset from: {out_file} "
                            f"(verified fingerprint & all {len(expected_cols)} columns)."
                        )
                        return cached_df
                logger.info(
                    f"Cached balanced dataset at {out_file} is missing/mismatched vs. current "
                    f"fingerprint ({self.strategy}). Re-generating..."
                )

        counts = train_df[target_col].value_counts().to_dict()
        n_0 = int(counts.get(0, 0))
        n_1 = int(counts.get(1, 0))
        deficit = n_0 - n_1

        logger.info(f"Class distribution before balancing - Class 0: {n_0}, Class 1: {n_1} (Deficit: {deficit})")

        if n_1 == 0:
            raise ValueError("Cannot balance dataset: minority class (1) has 0 samples.")

        if deficit <= 0:
            logger.info("Dataset is already balanced or minority is class 0. Returning original data.")
            return train_df.copy()

        if self.strategy == "tabrep":
            logger.info(f"Training TabRep-Flow model on minority class (Class 1, N={n_1}) to synthesize {deficit} samples...")
            minority_features = train_df[train_df[target_col] == 1].drop(columns=[target_col]).copy()
            effective_device = "cpu" if not self.enable_gpu else self.device

            self.diffusion_model_ = TabRepDiffusionModel(
                num_timesteps=self.timesteps,
                hidden_dims=self.hidden_dims,
                dim_t=self.dim_t,
                dropout=self.dropout,
                activation=self.activation,
                architecture=self.architecture,
                snap_discrete_levels=self.snap_discrete_levels,
                device=effective_device,
                random_state=self.random_state,
            )
            self.diffusion_model_.fit(
                minority_features,
                cat_cols=cat_cols,
                num_cols=num_cols,
                discrete_cols=discrete_cols,
                categorization=categorization,
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=self.lr,
                weight_decay=self.weight_decay,
                lr_scheduler_factor=self.lr_scheduler_factor,
                lr_scheduler_patience=self.lr_scheduler_patience,
            )

            synthetic_samples = self.diffusion_model_.sample(
                num_samples=deficit,
                batch_size=max(self.batch_size, 256),
                solver=self.solver,
                seed=self.random_state,
            )

            metrics_df, summary = compute_distribution_metrics(minority_features, synthetic_samples)
            if save_diagnostics:
                table_out = Path(diagnostics_table_path)
                fig_out = Path(diagnostics_fig_path)
                table_out.parent.mkdir(parents=True, exist_ok=True)
                fig_out.parent.mkdir(parents=True, exist_ok=True)

                metrics_df.to_csv(table_out, index=False)
                plot_distribution_audit(minority_features, synthetic_samples, metrics_df, output_path=str(fig_out))
                logger.info(f"Saved distribution audit table to {table_out} and figure to {fig_out}")
            logger.info(
                f"Synthetic Audit Summary: Mean Numerical KS = {summary['mean_ks_numerical']:.4f}, "
                f"Mean Nominal TVD = {summary['mean_tvd_nominal']:.4f}, "
                f"Mean Wasserstein = {summary['mean_wasserstein']:.4f}, "
                f"Mean OOB = {summary['mean_oob_pct']:.2f}%, "
                f"Corr MAE = {summary['corr_matrix_mae']:.4f}, "
                f"Exact Memorization = {summary['exact_copy_rate_pct']:.1f}%"
            )

            assert_synthetic_validity(minority_features, synthetic_samples, precomputed_summary=summary)
            balanced_df = self._append_and_shuffle(train_df, synthetic_samples, target_col)

        elif self.strategy in ("smote", "smote_nc"):
            from imblearn.over_sampling import SMOTE, SMOTENC

            X_raw = train_df.drop(columns=[target_col]).copy()
            y_raw = train_df[target_col].astype(int).copy()
            resolved_cats = self._resolve_nominal_cols(X_raw, categorization, cat_cols)

            cat_indices = [X_raw.columns.get_loc(c) for c in resolved_cats]
            effective_k = min(self.k_neighbors, max(1, n_1 - 1))

            if cat_indices:
                logger.info(
                    f"Applying SMOTENC (k_neighbors={effective_k}, {len(cat_indices)} nominal cols, "
                    f"{X_raw.shape[1] - len(cat_indices)} numerical cols) to synthesize +{deficit} Class 1 samples..."
                )
                for c in resolved_cats:
                    X_raw[c] = X_raw[c].astype(str)
                sampler = SMOTENC(
                    categorical_features=cat_indices,
                    sampling_strategy="auto",
                    k_neighbors=effective_k,
                    random_state=self.random_state,
                )
            else:
                logger.info(f"Applying SMOTE (k_neighbors={effective_k}) to synthesize +{deficit} Class 1 samples...")
                sampler = SMOTE(
                    sampling_strategy="auto",
                    k_neighbors=effective_k,
                    random_state=self.random_state,
                )

            X_res, y_res = sampler.fit_resample(X_raw, y_raw)
            X_res_df = pd.DataFrame(X_res, columns=X_raw.columns)
            for c in resolved_cats:
                X_res_df[c] = X_res_df[c].astype(str)
            for c in X_raw.columns:
                if c not in resolved_cats:
                    X_res_df[c] = pd.to_numeric(X_res_df[c], errors="coerce")

            n_real = len(train_df)
            X_res_df[target_col] = np.asarray(y_res, dtype=int)
            is_syn = np.zeros(len(X_res_df), dtype=int)
            is_syn[n_real:] = 1
            X_res_df["is_synthetic"] = is_syn
            balanced_df = X_res_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        elif self.strategy == "ctgan":
            import random as _py_random
            import torch
            from sdv.metadata import Metadata
            from sdv.single_table import CTGANSynthesizer

            _py_random.seed(self.random_state)
            np.random.seed(self.random_state)
            torch.manual_seed(self.random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_state)

            minority_features = train_df[train_df[target_col] == 1].drop(columns=[target_col]).copy()
            resolved_cats = self._resolve_nominal_cols(minority_features, categorization, cat_cols)

            columns_meta = {}
            for c in minority_features.columns:
                if c in resolved_cats:
                    minority_features[c] = minority_features[c].astype(str)
                    columns_meta[c] = {"sdtype": "categorical"}
                else:
                    columns_meta[c] = {"sdtype": "numerical"}

            metadata = Metadata.load_from_dict({
                "METADATA_SPEC_VERSION": "V1",
                "tables": {"pisa_minority": {"columns": columns_meta}},
            })

            # Ensure batch_size is divisible by pac and <= len(minority_features)
            eff_pac = min(self.pac, max(1, len(minority_features)))
            raw_bs = min(self.batch_size, len(minority_features))
            eff_bs = max(eff_pac, (raw_bs // eff_pac) * eff_pac)
            use_cuda = bool(self.enable_gpu and torch.cuda.is_available())

            logger.info(
                f"Training SDV CTGANSynthesizer on minority Class 1 (N={n_1}, epochs={self.epochs}, "
                f"batch_size={eff_bs}, pac={eff_pac}, enable_gpu={use_cuda}) to synthesize +{deficit} samples..."
            )
            synthesizer = CTGANSynthesizer(
                metadata=metadata,
                epochs=self.epochs,
                batch_size=eff_bs,
                generator_lr=self.generator_lr,
                discriminator_lr=self.discriminator_lr,
                pac=eff_pac,
                enable_gpu=use_cuda,
                verbose=False,
            )
            # SDV 2.x expects {table_name: DataFrame}; handle SDV 1.x DataFrame fallback cleanly
            # Keep CTGAN's DataTransformer in-process so joblib does not spawn PyTorch workers
            import gc
            from joblib import parallel_backend

            with parallel_backend("threading", n_jobs=1):
                try:
                    synthesizer.fit({"pisa_minority": minority_features})
                except (TypeError, ValueError, KeyError):
                    synthesizer.fit(minority_features)
                raw_sampled = synthesizer.sample(num_rows=deficit)
            del synthesizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if isinstance(raw_sampled, dict):
                synthetic_samples = next(iter(raw_sampled.values()))
            else:
                synthetic_samples = raw_sampled
            synthetic_samples = synthetic_samples[minority_features.columns].copy()
            for c in resolved_cats:
                synthetic_samples[c] = synthetic_samples[c].astype(str)

            balanced_df = self._append_and_shuffle(train_df, synthetic_samples, target_col)

        elif self.strategy == "random_oversample":
            logger.info(f"Applying Random Oversampling to Class 1 (+{deficit} samples)...")
            minority_df = (
                train_df[train_df[target_col] == 1]
                .drop(columns=[target_col])
                .sample(n=deficit, replace=True, random_state=self.random_state)
                .copy()
            )
            balanced_df = self._append_and_shuffle(train_df, minority_df, target_col)

        else:
            raise ValueError(f"Unsupported balancing strategy: {self.strategy}")

        self._validate_balanced_output(balanced_df, train_df, target_col)

        new_counts = balanced_df[target_col].value_counts().to_dict()
        logger.info(f"Balanced dataset ready: Class 0: {new_counts.get(0, 0)}, Class 1: {new_counts.get(1, 0)}")

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
            balanced_df.to_parquet(tmp_file, index=False)
            os.replace(tmp_file, out_file)

            sidecar_path = self._cache_sidecar_path(out_file)
            sidecar_tmp = Path(f"{sidecar_path}.tmp")
            sidecar_tmp.write_text(json.dumps(expected_fp, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(sidecar_tmp, sidecar_path)
            logger.info(f"Saved balanced dataset to: {out_file} (sidecar: {sidecar_path.name})")

        return balanced_df


def balance_fold_data(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    strategy: str = "tabrep",
    random_state: int = 42,
    categorization: Optional[Any] = None,
    cat_cols: Optional[List[str]] = None,
    num_cols: Optional[List[str]] = None,
    discrete_cols: Optional[List[str]] = None,
    diffusion_config: Optional[Dict[str, Any]] = None,
    device: Optional[str] = None,
    return_synthetic_only: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Balances a single training fold to a 1:1 ratio strictly using X_tr[y_tr == 1].
    Supports 'tabrep' (Official TabRep-Flow) and 'random_oversample'.
    When `return_synthetic_only=True`, returns only the newly synthesized minority rows
    so callers can preserve OOF encoding parity on real rows.
    """
    n_0 = int((y_tr == 0).sum())
    n_1 = int((y_tr == 1).sum())
    if n_1 == 0:
        raise ValueError("Cannot balance fold: minority class (1) has 0 samples.")
    deficit = n_0 - n_1
    if deficit <= 0:
        if return_synthetic_only:
            return X_tr.iloc[:0].copy(), y_tr.iloc[:0].astype(int).copy()
        return X_tr.copy(), y_tr.copy()

    strat = strategy.lower()
    if strat == "tabrep":
        cfg = diffusion_config or {}
        net_cfg = cfg.get("network", {}) if "network" in cfg else cfg
        tr_cfg = cfg.get("training", {}) if "training" in cfg else cfg

        balancer = DatasetBalancer(
            strategy="tabrep",
            epochs=tr_cfg.get("cv_epochs", tr_cfg.get("epochs", 500)),
            batch_size=tr_cfg.get("batch_size", 512),
            lr=tr_cfg.get("learning_rate", 0.001),
            weight_decay=tr_cfg.get("weight_decay", 5e-4),
            timesteps=tr_cfg.get("timesteps", 50),
            hidden_dims=net_cfg.get("hidden_dims", [1024, 2048, 2048, 1024]),
            dim_t=net_cfg.get("dim_t", 1024),
            dropout=net_cfg.get("dropout", 0.0),
            activation=net_cfg.get("activation", "relu"),
            architecture=net_cfg.get("architecture", "tabrep_mlp"),
            snap_discrete_levels=cfg.get("snap_discrete_levels", True),
            lr_scheduler_factor=tr_cfg.get("lr_scheduler_factor", 0.9),
            lr_scheduler_patience=tr_cfg.get("lr_scheduler_patience", 30),
            solver=tr_cfg.get("solver", "heun"),
            device=device,
            random_state=random_state,
        )
        fold_train = X_tr.copy()
        fold_train["target"] = y_tr.values

        if categorization is None and cat_cols is None and num_cols is None:
            num_cols = [c for c in X_tr.columns if np.issubdtype(X_tr[c].dtype, np.number)]
            cat_cols = [c for c in X_tr.columns if c not in num_cols]

        balanced_fold = balancer.balance_training_data(
            train_df=fold_train,
            target_col="target",
            output_path=None,
            cat_cols=cat_cols,
            num_cols=num_cols,
            discrete_cols=discrete_cols,
            categorization=categorization,
            save_diagnostics=False,
        )
        drop_cols = [c for c in ["target", "is_synthetic"] if c in balanced_fold.columns]
        if return_synthetic_only:
            syn_rows = balanced_fold[balanced_fold["is_synthetic"] == 1]
            X_syn = syn_rows.drop(columns=drop_cols).reset_index(drop=True)
            y_syn = syn_rows["target"].astype(int).reset_index(drop=True)
            return X_syn, y_syn
        X_bal = balanced_fold.drop(columns=drop_cols)
        y_bal = balanced_fold["target"].astype(int)
        return X_bal, y_bal

    elif strat == "random_oversample":
        minority_idx = y_tr[y_tr == 1].index
        sampled_idx = np.random.RandomState(random_state).choice(minority_idx, size=deficit, replace=True)
        X_syn = X_tr.loc[sampled_idx]
        y_syn = y_tr.loc[sampled_idx]
        if return_synthetic_only:
            return X_syn.reset_index(drop=True), y_syn.astype(int).reset_index(drop=True)
        X_bal = pd.concat([X_tr, X_syn], axis=0).reset_index(drop=True)
        y_bal = pd.concat([y_tr, y_syn], axis=0).reset_index(drop=True)
        return X_bal, y_bal

    else:
        raise ValueError(f"Unsupported fold balancing strategy: {strategy}")
