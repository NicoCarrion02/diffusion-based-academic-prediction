"""
Dataset balancing orchestrator using Official TabRep-Flow generation.
Includes benchmark oversamplers (RandomOverSampler) and automated statistical quality verification.

Task-Specific Formulation Note:
While general tabular benchmarks synthesize the joint table (X, y), this thesis investigates
minority-class augmentation under severe educational proficiency imbalance (~2:1 in Argentina
PISA 2022). DatasetBalancer therefore fits TabRep-Flow exclusively on the real training minority
cohort (Class 1: PV1MATH >= 420.07) to synthesize the exact deficit (N_0 - N_1) required for
1:1 class parity without altering real student observations.
"""

import logging
from pathlib import Path
from typing import Optional, Any, List
import pandas as pd

from .tabrep_adapter import TabRepDiffusionModel
from .diagnostics import compute_distribution_metrics, plot_distribution_audit, assert_synthetic_validity

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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
        Generates synthetic minority instances (Class 1) using Official TabRep-Flow generation.
        """
        if output_path is not None:
            out_file = Path(output_path)
            if out_file.exists() and not force:
                cached_df = pd.read_parquet(out_file)
                expected_cols = set(train_df.columns)
                cached_cols = set(c for c in cached_df.columns if c != "is_synthetic")
                if expected_cols == cached_cols:
                    logger.info(f"Loading cached balanced dataset from: {out_file} (matches all {len(expected_cols)} features).")
                    return cached_df
                logger.info("Cached balanced dataset columns do not match current training features. Re-generating with TabRep...")

        counts = train_df[target_col].value_counts().to_dict()
        n_0 = counts.get(0, 0)
        n_1 = counts.get(1, 0)
        deficit = n_0 - n_1

        logger.info(f"Class distribution before balancing - Class 0: {n_0}, Class 1: {n_1} (Deficit: {deficit})")

        if deficit <= 0:
            logger.info("Dataset is already balanced or minority is class 0. Returning original data.")
            return train_df.copy()

        if self.strategy == "tabrep":
            logger.info(f"Training TabRep-Flow model on minority class (Class 1, N={n_1}) to synthesize {deficit} samples...")
            minority_features = train_df[train_df[target_col] == 1].drop(columns=[target_col]).copy()

            self.diffusion_model_ = TabRepDiffusionModel(
                num_timesteps=self.timesteps,
                hidden_dims=self.hidden_dims,
                dim_t=self.dim_t,
                dropout=self.dropout,
                activation=self.activation,
                architecture=self.architecture,
                snap_discrete_levels=self.snap_discrete_levels,
                device=self.device,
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

            assert_synthetic_validity(minority_features, synthetic_samples)

            synthetic_samples[target_col] = 1
            synthetic_samples["is_synthetic"] = 1

            train_df_real = train_df.copy()
            train_df_real["is_synthetic"] = 0

            balanced_df = pd.concat([train_df_real, synthetic_samples], axis=0, ignore_index=True)
            balanced_df = balanced_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        elif self.strategy in ("smote", "smote_nc"):
            import numpy as np
            from imblearn.over_sampling import SMOTE, SMOTENC

            X_raw = train_df.drop(columns=[target_col]).copy()
            y_raw = train_df[target_col].astype(int).copy()
            if categorization is not None:
                resolved_cats = [c for c in categorization.nominal_cols if c in X_raw.columns]
            elif cat_cols is not None:
                resolved_cats = [c for c in cat_cols if c in X_raw.columns]
            else:
                resolved_cats = [c for c in X_raw.columns if not np.issubdtype(X_raw[c].dtype, np.number)]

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
            import numpy as np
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
            if categorization is not None:
                resolved_cats = [c for c in categorization.nominal_cols if c in minority_features.columns]
            elif cat_cols is not None:
                resolved_cats = [c for c in cat_cols if c in minority_features.columns]
            else:
                resolved_cats = [
                    c for c in minority_features.columns
                    if not np.issubdtype(minority_features[c].dtype, np.number)
                ]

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
            try:
                synthesizer.fit({"pisa_minority": minority_features})
            except Exception:
                synthesizer.fit(minority_features)
            raw_sampled = synthesizer.sample(num_rows=deficit)
            if isinstance(raw_sampled, dict):
                synthetic_samples = next(iter(raw_sampled.values()))
            else:
                synthetic_samples = raw_sampled
            synthetic_samples = synthetic_samples[minority_features.columns].copy()
            for c in resolved_cats:
                synthetic_samples[c] = synthetic_samples[c].astype(str)

            synthetic_samples[target_col] = 1
            synthetic_samples["is_synthetic"] = 1

            train_df_real = train_df.copy()
            train_df_real["is_synthetic"] = 0

            balanced_df = pd.concat([train_df_real, synthetic_samples], axis=0, ignore_index=True)
            balanced_df = balanced_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        elif self.strategy == "random_oversample":
            logger.info(f"Applying Random Oversampling to Class 1 (+{deficit} samples)...")
            minority_df = train_df[train_df[target_col] == 1].sample(n=deficit, replace=True, random_state=self.random_state)
            minority_df["is_synthetic"] = 1
            train_df_real = train_df.copy()
            train_df_real["is_synthetic"] = 0
            balanced_df = pd.concat([train_df_real, minority_df], axis=0, ignore_index=True)
            balanced_df = balanced_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        else:
            raise ValueError(f"Unsupported balancing strategy: {self.strategy}")

        new_counts = balanced_df[target_col].value_counts().to_dict()
        logger.info(f"Balanced dataset ready: Class 0: {new_counts.get(0, 0)}, Class 1: {new_counts.get(1, 0)}")

        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            balanced_df.to_parquet(out_file, index=False)
            logger.info(f"Saved balanced dataset to: {out_file}")

        return balanced_df
