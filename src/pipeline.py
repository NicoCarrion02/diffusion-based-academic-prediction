"""
Master pipeline orchestrator for the Academic Prediction Diffusion Project.
Supports execution of individual steps or complete end-to-end runs, with both
automatic (`--mode auto`) and manual (`--mode manual --model ...`) model selection
under a leakage-free Nested Cross-Validation protocol.
All steps are idempotent unless `force=True` (or explicit CLI selection overrides) are passed.
"""

import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.data.converter import convert_sas_to_parquet
from src.data.downloader import ensure_raw_dataset
from src.data.loader import prepare_train_test_data
from src.evaluation.explainability import (
    compute_permutation_shap_explanations,
    compute_shap_explanations,
    compute_shap_rank_concordance,
    plot_shap_global_importance,
    plot_shap_summary,
    plot_shap_waterfall_cases,
)
from src.evaluation.metrics import compute_binary_metrics, evaluate_predictions, format_metrics_table
from src.evaluation.plots import (
    plot_confusion_matrices,
    plot_feature_importances,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from src.evaluation.statistical_tests import compute_holdout_two_test_blocks
from src.evaluation.tuning import (
    MODEL_DISPLAY_NAMES,
    REGIME_DISPLAY_NAMES,
    NestedFoldCacheManager,
    NestedModelTunerSelector,
)
from src.features.cleaner import categorize_pisa_features, clean_pisa_survey_codes
from src.features.preprocessor import FeatureEncoderScaler, NativeImputer
from src.features.selector import FeatureSelector
from src.models.classifiers.xgboost_classifier import train_xgboost
from src.models.classifiers.random_forest import train_random_forest
from src.models.classifiers.tabpfn_classifier import (
    build_tabpfn_classifier,
    ensure_env_loaded,
    is_tabpfn_available,
    train_tabpfn,
)
from src.models.diffusion.balancer import DatasetBalancer
from src.models.diffusion.tabrep_adapter import set_seed

logger = logging.getLogger(__name__)


class MasterPipeline:
    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        features_path: str = "configs/features.yaml",
        models_path: str = "configs/models.yaml",
    ):
        ensure_env_loaded()
        self.config = self._load_yaml(config_path)
        self.feat_cfg = self._load_yaml(features_path)
        self.model_cfg = self._load_yaml(models_path)
        set_seed(int(self.config.get("execution", {}).get("seed", 42)))

        from src.data.metadata_explorer import PISAMetadataExplorer

        cfg_d = self.config["data"]
        sas_data_path = str(Path(cfg_d["raw_dir"]) / cfg_d["sas_filename"])
        sas_format_path = str(Path(cfg_d["raw_dir"]) / cfg_d.get("sas_format_filename", "CY08MSP_STU_QQQ.FORMAT.SAS"))
        cache_path = cfg_d.get("metadata_dict_path", "data/interim/pisa_metadata_dictionary.json")
        self.explorer = PISAMetadataExplorer(
            sas_data_path=sas_data_path,
            sas_format_path=sas_format_path,
            cache_path=cache_path,
        )

    @staticmethod
    def _load_yaml(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def run_download(self, force: bool = False, force_download: bool = False) -> Path:
        """Step 1: Ensure raw dataset and format definitions are present locally."""
        cfg = self.config["data"]
        return ensure_raw_dataset(
            raw_dir=cfg["raw_dir"],
            sas_filename=cfg["sas_filename"],
            sas_format_filename=cfg.get("sas_format_filename", "CY08MSP_STU_QQQ.FORMAT.SAS"),
            zip_filename=cfg["zip_filename"],
            download_url=cfg["download_url"],
            force=force,
            force_download=force_download,
        )

    def run_convert(self, force: bool = False) -> Path:
        """Step 2: Convert SAS7BDAT to compressed Parquet."""
        cfg = self.config["data"]
        sas_path = Path(cfg["raw_dir"]) / cfg["sas_filename"]
        return convert_sas_to_parquet(
            sas_path=str(sas_path),
            parquet_path=cfg["interim_parquet"],
            force=force,
        )

    def run_metadata_dictionary(self, force: bool = False) -> Dict[str, Any]:
        """Step 2b: Build and cache authoritative OECD metadata dictionary."""
        dictionary = self.explorer.build_dictionary(force_reload=force)
        logger.info(f"Metadata dictionary verified: {len(dictionary)} variables in {self.explorer.cache_path}")
        return dictionary

    def run_prepare(self, force: bool = False):
        """Step 3: Filter Argentina, define binary target, stratified split."""
        cfg_d = self.config["data"]
        cfg_s = self.config["scope"]
        cfg_sp = self.config["split"]
        return prepare_train_test_data(
            interim_parquet=cfg_d["interim_parquet"],
            train_out=cfg_d["train_parquet"],
            test_out=cfg_d["test_parquet"],
            country_code=cfg_s["country_code"],
            target_col=cfg_s["target_column"],
            threshold=cfg_s["threshold"],
            test_size=cfg_sp["test_size"],
            random_state=cfg_sp["random_state"],
            stratify=bool(cfg_sp.get("stratify", True)),
            force=force,
            metadata_explorer=self.explorer,
        )

    def run_feature_selection(self, force: bool = False):
        """
        Step 4: Fit top-k feature selection and native imputation on the full training split
        for final holdout refit and TabRep synthesis (`train_selected.parquet` / `test_selected.parquet`).
        Note: Cross-validation inside `run_benchmark` re-runs `FeatureSelector` independently
        within each CV fold on `train.parquet` to prevent fold-level feature-selection leakage.
        """
        processed_dir = Path(self.config["data"]["processed_dir"])
        train_sel_path = processed_dir / "train_selected.parquet"
        test_sel_path = processed_dir / "test_selected.parquet"
        scores_path = Path(self.config["outputs"]["tables_dir"]) / "feature_selection_scores.csv"

        if not force and train_sel_path.exists() and test_sel_path.exists():
            logger.info(f"Cached selected datasets found in {processed_dir}. Skipping (use --force to recompute).")
            X_train_proc = pd.read_parquet(train_sel_path)
            X_test_proc = pd.read_parquet(test_sel_path)
            feat_cols = [c for c in X_train_proc.columns if c != "target"]
            self.cat_registry_ = categorize_pisa_features(X_train_proc[feat_cols], self.explorer)
            return X_train_proc, X_test_proc, feat_cols

        train_df = pd.read_parquet(self.config["data"]["train_parquet"])
        test_df = pd.read_parquet(self.config["data"]["test_parquet"])

        target_col = "target"
        X_train_raw = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test_raw = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]

        sel_cfg = self.feat_cfg["selection"]
        prep_cfg = self.feat_cfg["preprocessing"]

        if prep_cfg.get("clean_survey_codes", True):
            logger.info("Applying metadata-driven PISA survey code cleaning before feature selection...")
            X_train_raw = clean_pisa_survey_codes(X_train_raw, self.explorer)
            X_test_raw = clean_pisa_survey_codes(X_test_raw, self.explorer)

        selector = FeatureSelector(
            target_k=sel_cfg["target_k"],
            max_missing_ratio=sel_cfg["max_missing_ratio"],
            variance_threshold=sel_cfg["variance_threshold"],
            method=sel_cfg.get("method", "hybrid_importance"),
            random_state=self.config["execution"]["seed"],
        )
        selector.fit(X_train_raw, y_train, metadata_explorer=self.explorer)
        selector.save_scores(str(scores_path))

        X_train_sel = selector.transform(X_train_raw)
        X_test_sel = selector.transform(X_test_raw)

        cat_registry = categorize_pisa_features(X_train_sel, self.explorer)
        self.cat_registry_ = cat_registry

        imputer = NativeImputer(
            categorization=cat_registry,
            numerical_strategy=prep_cfg.get("numerical_imputer", "median"),
            nominal_missing_token=prep_cfg.get("nominal_missing_token", "MISSING"),
        )
        X_train_proc = imputer.fit_transform(X_train_sel)
        X_test_proc = imputer.transform(X_test_sel)

        processed_dir.mkdir(parents=True, exist_ok=True)
        X_train_proc = X_train_proc.copy()
        X_train_proc["target"] = y_train.values
        X_test_proc = X_test_proc.copy()
        X_test_proc["target"] = y_test.values

        X_train_proc.to_parquet(train_sel_path, index=False)
        X_test_proc.to_parquet(test_sel_path, index=False)
        logger.info(f"Saved native processed train/test datasets to {processed_dir}")

        return X_train_proc, X_test_proc, selector.selected_features_

    def run_diffusion_balancing(self, force: bool = False):
        """Step 5: Train Official TabRep-Flow model on minority class to balance training data 1:1."""
        processed_dir = Path(self.config["data"]["processed_dir"])
        train_path = processed_dir / "train_selected.parquet"
        if not train_path.exists():
            self.run_feature_selection(force=force)

        train_df = pd.read_parquet(train_path)
        diff_cfg = self.model_cfg["diffusion"]
        net_cfg = diff_cfg.get("network", {})
        train_cfg = diff_cfg.get("training", {})

        tables_dir = Path(self.config["outputs"]["tables_dir"])
        figures_dir = Path(self.config["outputs"]["figures_dir"])
        use_gpu = bool(self.config["execution"].get("use_gpu", True))
        resolved_device = "auto" if use_gpu else "cpu"

        balancer = DatasetBalancer(
            strategy="tabrep",
            epochs=train_cfg.get("epochs", 600),
            batch_size=train_cfg.get("batch_size", 512),
            lr=train_cfg.get("learning_rate", 0.001),
            weight_decay=train_cfg.get("weight_decay", 5e-4),
            timesteps=train_cfg.get("timesteps", 50),
            hidden_dims=net_cfg.get("hidden_dims", [1024, 2048, 2048, 1024]),
            dim_t=net_cfg.get("dim_t", 1024),
            dropout=net_cfg.get("dropout", 0.0),
            activation=net_cfg.get("activation", "relu"),
            architecture=net_cfg.get("architecture", "tabrep_mlp"),
            snap_discrete_levels=diff_cfg.get("snap_discrete_levels", True),
            lr_scheduler_factor=train_cfg.get("lr_scheduler_factor", 0.9),
            lr_scheduler_patience=train_cfg.get("lr_scheduler_patience", 30),
            solver=train_cfg.get("solver", "heun"),
            device=resolved_device,
            random_state=self.config["execution"]["seed"],
        )

        reg = getattr(self, "cat_registry_", None)
        if reg is None:
            feature_cols = [c for c in train_df.columns if c != "target"]
            reg = categorize_pisa_features(train_df[feature_cols], self.explorer)
            self.cat_registry_ = reg

        balanced_df = balancer.balance_training_data(
            train_df=train_df,
            target_col="target",
            output_path=self.config["data"]["train_balanced_parquet"],
            force=force,
            categorization=reg,
            save_diagnostics=True,
            diagnostics_table_path=str(tables_dir / "tabrep_distribution_metrics.csv"),
            diagnostics_fig_path=str(figures_dir / "tabrep_distribution_audit.png"),
        )
        return balanced_df

    @staticmethod
    def _encode_holdout_balanced_with_oof_parity(
        encoder_real: FeatureEncoderScaler,
        X_train_unbal_enc: pd.DataFrame,
        y_train_unbal: pd.Series,
        balanced_df: Optional[pd.DataFrame],
        feature_order: List[str],
        target_col: str,
        random_state: int,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series]]:
        """
        Preserve 5-fold OOF target-encoding parity across real and synthetic rows:
        real rows reuse `X_train_unbal_enc`, and synthetic rows (`is_synthetic == 1`)
        call `encoder_real.transform_synthetic_oof(...)`.
        """
        if balanced_df is None:
            return None, None
        if "is_synthetic" in balanced_df.columns:
            syn_df = balanced_df[balanced_df["is_synthetic"] == 1]
            X_syn_raw = syn_df[feature_order].reset_index(drop=True)
            y_syn = syn_df[target_col].astype(int).reset_index(drop=True)
            X_syn_enc = (
                encoder_real.transform_synthetic_oof(X_syn_raw, random_state=random_state).reset_index(drop=True)
                if len(X_syn_raw) > 0
                else X_train_unbal_enc.iloc[:0].copy()
            )
            X_bal = pd.concat([X_train_unbal_enc.reset_index(drop=True), X_syn_enc], axis=0, ignore_index=True)
            y_bal = pd.concat([y_train_unbal.reset_index(drop=True).astype(int), y_syn], axis=0, ignore_index=True)
            perm = np.random.RandomState(int(random_state)).permutation(len(y_bal))
            return X_bal.iloc[perm].reset_index(drop=True), y_bal.iloc[perm].reset_index(drop=True)
        X_bal_raw = balanced_df[feature_order]
        return encoder_real.transform(X_bal_raw), balanced_df[target_col].astype(int).reset_index(drop=True)

    @staticmethod
    def _release_gpu_memory() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _fit_and_eval_holdout_model(
        m_key: str,
        reg_key: str,
        X_tr_fit: pd.DataFrame,
        y_tr_fit: pd.Series,
        X_test_enc: pd.DataFrame,
        y_test: pd.Series,
        base_cfg: Dict[str, Any],
        tuned_params: Dict[str, Any],
        resolved_mode: str,
        tuning_source: str,
        is_champion: bool,
        optimal_threshold: Optional[float],
        seed: int,
    ) -> Tuple[Optional[Any], Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """Train a single holdout classifier, compute fixed-0.50 metrics, and append CV-derived threshold diagnostics."""
        fit_params = dict(base_cfg)
        fit_params.update(tuned_params)
        fit_params["random_state"] = seed

        disp_name = f"{MODEL_DISPLAY_NAMES[m_key]} ({REGIME_DISPLAY_NAMES[reg_key]})"
        logger.info(f"--- Holdout Final Refit & Vaulted Test Eval: {disp_name} ---")

        if m_key == "random_forest":
            clf_obj, y_pred, y_prob = train_random_forest(
                X_train=X_tr_fit, y_train=y_tr_fit, X_test=X_test_enc, **fit_params
            )
        elif m_key == "xgboost":
            clf_obj, y_pred, y_prob = train_xgboost(
                X_train=X_tr_fit, y_train=y_tr_fit, X_test=X_test_enc, **fit_params
            )
        elif m_key == "tabpfn":
            clf_obj, y_pred, y_prob = train_tabpfn(
                X_train=X_tr_fit, y_train=y_tr_fit, X_test=X_test_enc, **fit_params
            )
        else:
            return None, None, None, None

        if clf_obj is None or y_pred is None or y_prob is None:
            return None, None, None, None

        m_row = evaluate_predictions(y_test.values, y_pred, y_prob, model_name=disp_name)
        m_row["selection_mode"] = resolved_mode
        m_row["tuning_source"] = tuning_source
        m_row["is_cv_selected_champion"] = bool(is_champion)

        if optimal_threshold is not None and np.isfinite(optimal_threshold):
            y_pred_tuned = (np.asarray(y_prob, dtype=np.float64) >= float(optimal_threshold)).astype(int)
            tuned_m = compute_binary_metrics(y_test.values, y_pred_tuned, y_prob)
            m_row["optimal_threshold"] = round(float(optimal_threshold), 4)
            m_row["f1_high_performing_tuned_thresh"] = float(tuned_m["f1_high_performing"])
            m_row["recall_high_performing_tuned_thresh"] = float(tuned_m["recall_high_performing"])
        else:
            m_row["optimal_threshold"] = np.nan
            m_row["f1_high_performing_tuned_thresh"] = np.nan
            m_row["recall_high_performing_tuned_thresh"] = np.nan

        return clf_obj, y_pred, y_prob, m_row

    def run_benchmark(
        self,
        force: bool = False,
        mode: Optional[str] = None,
        selected_models: Optional[List[str]] = None,
        regime: Optional[str] = None,
        primary_metric: Optional[str] = None,
        n_trials_override: Optional[int] = None,
        no_tune: bool = False,
        enable_tabpfn_shap: bool = False,
    ) -> pd.DataFrame:
        """
        Step 6: Execute leakage-free Nested CV tuning & model selection on `train.parquet`,
        refit models with CV-selected hyperparameters on 100% training data (using real-cohort
        OOF target encoding), evaluate ONCE on vaulted `test.parquet`, and generate statistical
        inference tables + SHAP interpretability figures.
        """
        sel_cfg = self.model_cfg.get("selection", {})
        tune_cfg = self.model_cfg.get("tuning", {})
        val_cfg = self.model_cfg.get("validation", {})
        feat_sel_cfg = self.feat_cfg["selection"]
        enc_cfg = self.feat_cfg["encoding"]
        prep_cfg = self.feat_cfg["preprocessing"]

        resolved_mode = mode or sel_cfg.get("mode", "auto")
        resolved_regime = regime or sel_cfg.get("regime", "both")
        resolved_metric = primary_metric or sel_cfg.get("primary_metric", "f1_high_performing")
        resolved_strategy = "none" if no_tune else tune_cfg.get("strategy", "tpe")
        seed = int(self.config["execution"]["seed"])
        use_gpu = bool(self.config["execution"].get("use_gpu", True))

        base_table_dir = Path(self.config["outputs"]["tables_dir"])
        base_fig_dir = Path(self.config["outputs"]["figures_dir"])
        if resolved_mode == "manual":
            table_dir = base_table_dir / "manual"
            fig_dir = base_fig_dir / "manual"
            model_slug = "_".join(m.strip().lower() for m in (selected_models or ["manual"]))
            bench_csv = table_dir / f"benchmark_results_{model_slug}_{resolved_regime}.csv"
        else:
            table_dir = base_table_dir
            fig_dir = base_fig_dir
            bench_csv = table_dir / "benchmark_results.csv"
        cv_sel_csv = table_dir / "cv_model_selection_results.csv"

        has_cli_override = any([
            mode is not None,
            selected_models is not None,
            regime is not None,
            primary_metric is not None,
            n_trials_override is not None,
            no_tune,
            enable_tabpfn_shap,
        ])
        if not force and not has_cli_override and bench_csv.exists() and cv_sel_csv.exists():
            logger.info(f"Cached benchmark tables found in {table_dir}. Skipping (use --force to recompute).")
            return pd.read_csv(bench_csv)

        classifier_cfgs = {k: dict(v) for k, v in self.model_cfg["classifiers"].items()}
        if not use_gpu and "tabpfn" in classifier_cfgs:
            classifier_cfgs["tabpfn"]["device"] = "cpu"

        train_raw_df = pd.read_parquet(self.config["data"]["train_parquet"])
        y_train_full = train_raw_df["target"].astype(int)
        X_train_full = train_raw_df.drop(columns=["target"])
        if prep_cfg.get("clean_survey_codes", True):
            X_train_full = clean_pisa_survey_codes(X_train_full, self.explorer)

        cache_manager = NestedFoldCacheManager(
            target_k=feat_sel_cfg["target_k"],
            max_missing_ratio=feat_sel_cfg["max_missing_ratio"],
            variance_threshold=feat_sel_cfg["variance_threshold"],
            selection_method=feat_sel_cfg.get("method", "hybrid_importance"),
            apply_feature_selection=True,
            categorical_strategy=enc_cfg["categorical_strategy"],
            scaler_type=prep_cfg["scaler"],
            target_encoder_smoothing=enc_cfg["target_encoder_smoothing"],
            numerical_imputer=prep_cfg.get("numerical_imputer", "median"),
            nominal_missing_token=prep_cfg.get("nominal_missing_token", "MISSING"),
            balancer_strategy="tabrep",
            diffusion_config=self.model_cfg["diffusion"],
            metadata_explorer=self.explorer,
            cache_dir=self.config["data"].get("cv_cache_dir", "data/processed/cv_cache"),
            force=force,
        )

        tuner = NestedModelTunerSelector(
            mode=resolved_mode,
            selected_models=selected_models,
            regime=resolved_regime,
            primary_metric=resolved_metric,
            tie_breakers=sel_cfg.get("tie_breakers", ["balanced_accuracy", "pr_auc", "roc_auc"]),
            strategy=resolved_strategy,
            outer_cv_folds=tune_cfg.get("outer_cv_folds", 5),
            inner_cv_folds=tune_cfg.get("inner_cv_folds", 1),
            inner_val_ratio=tune_cfg.get("inner_val_ratio", 0.20),
            n_trials_by_model=tune_cfg.get("n_trials", {"random_forest": 20, "xgboost": 25, "tabpfn": 0}),
            n_trials_override=n_trials_override,
            evaluate_tabpfn_cv=val_cfg.get("evaluate_tabpfn_cv", True),
            classifier_configs=classifier_cfgs,
            random_state=seed,
        )

        if not tuner.selected_models:
            logger.warning(
                "No runnable models remained after checking package/token availability. "
                "Verify TABPFN_TOKEN / HF_TOKEN in .env or choose --model random_forest / xgboost."
            )
            return pd.DataFrame()

        nested_out = tuner.run_nested_selection(
            X_clean=X_train_full,
            y=y_train_full,
            cache_manager=cache_manager,
            output_tables_dir=str(table_dir),
        )
        canonical_params_map = nested_out["canonical_params_map"]
        optimal_thresholds_map = nested_out.get("optimal_thresholds_map", {})
        champion_info = nested_out["champion"]
        selection_df = nested_out["selection_df"]

        processed_dir = Path(self.config["data"]["processed_dir"])
        train_sel_path = processed_dir / "train_selected.parquet"
        test_sel_path = processed_dir / "test_selected.parquet"
        balanced_path = Path(self.config["data"]["train_balanced_parquet"])

        if not train_sel_path.exists() or not test_sel_path.exists():
            self.run_feature_selection(force=force)

        train_df = pd.read_parquet(train_sel_path)
        test_df = pd.read_parquet(test_sel_path)

        active_regimes = tuner.get_regimes()
        if "balanced" in active_regimes:
            if not balanced_path.exists():
                self.run_diffusion_balancing(force=force)
            balanced_df = pd.read_parquet(balanced_path)
        else:
            balanced_df = None

        target_col = "target"
        X_train_unbal = train_df.drop(columns=[target_col])
        y_train_unbal = train_df[target_col].astype(int)
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col].astype(int)

        if balanced_df is not None:
            drop_cols = [c for c in [target_col, "is_synthetic"] if c in balanced_df.columns]
            bal_feature_set = set(balanced_df.columns) - set(drop_cols)
            feature_order = [c for c in X_train_unbal.columns if c in bal_feature_set]
        else:
            feature_order = list(X_train_unbal.columns)

        X_train_unbal = X_train_unbal[feature_order]
        X_test = X_test[feature_order]

        cat_reg = getattr(self, "cat_registry_", None)
        if cat_reg is None:
            cat_reg = categorize_pisa_features(X_train_unbal, self.explorer)
            self.cat_registry_ = cat_reg

        encoder_real = FeatureEncoderScaler(
            categorical_strategy=enc_cfg["categorical_strategy"],
            scaler_type=prep_cfg["scaler"],
            target_encoder_smoothing=enc_cfg["target_encoder_smoothing"],
            categorization=cat_reg,
            random_state=seed,
        )
        X_train_unbal_enc = encoder_real.fit_transform(X_train_unbal, y_train_unbal)
        X_train_bal_enc, y_train_bal = self._encode_holdout_balanced_with_oof_parity(
            encoder_real=encoder_real,
            X_train_unbal_enc=X_train_unbal_enc,
            y_train_unbal=y_train_unbal,
            balanced_df=balanced_df,
            feature_order=feature_order,
            target_col=target_col,
            random_state=seed,
        )
        X_test_enc = encoder_real.transform(X_test)

        set_seed(seed)

        holdout_models = list(tuner.selected_models)
        if resolved_mode == "auto" and "tabpfn" not in holdout_models:
            if is_tabpfn_available(require_token=True):
                holdout_models.append("tabpfn")
            else:
                logger.warning(
                    "TabPFNv3 holdout evaluation skipped (TABPFN_TOKEN / HF_TOKEN not configured). "
                    "Executing benchmark cleanly with Random Forest and XGBoost."
                )

        results: List[Dict[str, Any]] = []
        models_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        models_cm: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        trained_objects: Dict[tuple, Any] = {}
        preds_store: Dict[tuple, tuple] = {}
        rf_importances: Optional[pd.Series] = None

        for m_key in holdout_models:
            base_cfg = dict(classifier_cfgs.get(m_key, {}))
            for reg_key in active_regimes:
                X_tr_fit = X_train_unbal_enc if reg_key == "unbalanced" else X_train_bal_enc
                y_tr_fit = y_train_unbal if reg_key == "unbalanced" else y_train_bal
                tuned_params = canonical_params_map.get((m_key, reg_key), {})
                opt_thresh = float(optimal_thresholds_map.get((m_key, reg_key), 0.50))
                is_champ = champion_info["model_key"] == m_key and champion_info["regime"] == reg_key
                if m_key == "tabpfn" and int(tuner.n_trials_by_model.get("tabpfn", 0)) <= 0:
                    tuning_src = "fixed_in_context"
                elif (m_key, reg_key) in canonical_params_map:
                    tuning_src = "nested_cv"
                else:
                    tuning_src = "config_default"

                clf_obj, y_pred, y_prob, m_row = self._fit_and_eval_holdout_model(
                    m_key=m_key,
                    reg_key=reg_key,
                    X_tr_fit=X_tr_fit,
                    y_tr_fit=y_tr_fit,
                    X_test_enc=X_test_enc,
                    y_test=y_test,
                    base_cfg=base_cfg,
                    tuned_params=tuned_params,
                    resolved_mode=resolved_mode,
                    tuning_source=tuning_src,
                    is_champion=is_champ,
                    optimal_threshold=opt_thresh,
                    seed=seed,
                )
                if clf_obj is None or y_pred is None or y_prob is None or m_row is None:
                    continue

                if m_key == "random_forest" and rf_importances is None:
                    rf_importances = pd.Series(
                        clf_obj.feature_importances_, index=X_tr_fit.columns
                    ).sort_values(ascending=False)

                disp_name = m_row["model"]
                results.append(m_row)
                models_curves[disp_name] = (y_test.values, y_prob)
                models_cm[disp_name] = (y_test.values, y_pred)
                preds_store[(m_key, reg_key)] = (y_pred, y_prob)
                if m_key == "tabpfn" and not is_champ and not enable_tabpfn_shap:
                    del clf_obj
                    self._release_gpu_memory()
                else:
                    trained_objects[(m_key, reg_key)] = clf_obj

        base_os_cfg = self.model_cfg.get("baseline_oversamplers", {})
        if (
            bool(base_os_cfg.get("enabled", True))
            and "balanced" in active_regimes
            and resolved_mode == "auto"
        ):
            baseline_rows, baseline_preds = self._evaluate_baseline_oversamplers_holdout(
                train_df=train_df,
                X_train_unbal_enc=X_train_unbal_enc,
                y_train_unbal=y_train_unbal,
                X_test_enc=X_test_enc,
                y_test=y_test,
                feature_order=feature_order,
                cat_reg=cat_reg,
                encoder_real=encoder_real,
                holdout_models=holdout_models,
                classifier_cfgs=classifier_cfgs,
                canonical_params_map=canonical_params_map,
                resolved_mode=resolved_mode,
                seed=seed,
                force=force,
            )
            results.extend(baseline_rows)
            preds_store.update(baseline_preds)

        res_df = format_metrics_table(results, output_path=str(bench_csv))

        self._save_holdout_statistical_tables(
            y_test=y_test,
            holdout_models=holdout_models,
            preds_store=preds_store,
            table_dir=table_dir,
        )

        fig_dir.mkdir(parents=True, exist_ok=True)
        if models_curves:
            plot_roc_curves(models_curves, str(fig_dir / "roc_curves.png"))
            plot_precision_recall_curves(models_curves, str(fig_dir / "precision_recall_curves.png"))
            plot_confusion_matrices(models_cm, str(fig_dir / "confusion_matrices.png"))
        if rf_importances is not None:
            plot_feature_importances(rf_importances, top_n=20, output_path=str(fig_dir / "feature_importance.png"))

        champ_key = (champion_info["model_key"], champion_info["regime"])
        champ_label = champion_info["candidate"]
        tp_shap_cfg = self.model_cfg.get("explainability", {}).get("tabpfn_shap", {})
        run_opt_in_tabpfn_shap = bool(enable_tabpfn_shap) or bool(tp_shap_cfg.get("enabled", False))

        logger.info(f"--- Champion SHAP Explainability ({champ_label}) ---")
        tree_shap_values = None
        tree_shap_label = "TreeSHAP"

        if champ_key[0] == "tabpfn" and champ_key in trained_objects:
            try:
                tp_model = trained_objects[champ_key]
                _, tp_prob = preds_store[champ_key]
                bg_df = X_train_unbal_enc if champ_key[1] == "unbalanced" else X_train_bal_enc
                y_bg = y_train_unbal if champ_key[1] == "unbalanced" else y_train_bal
                tp_cache = processed_dir / f"tabpfn_shap_cache_{champ_key[1]}.npz"

                cached_tp = None
                try:
                    tp_cfg = dict(classifier_cfgs.get("tabpfn", {}))
                    tp_cfg.update(canonical_params_map.get(champ_key, {}))
                    tp_cfg["random_state"] = seed
                    tp_cfg["fit_mode"] = "fit_with_cache"
                    cached_tp = build_tabpfn_classifier(**tp_cfg)
                    if cached_tp is not None:
                        cached_tp.fit(bg_df.values.astype(np.float32), y_bg.values.astype(int))
                except Exception as cache_exc:
                    logger.warning(f"TabPFN fit_with_cache fallback to standard model: {cache_exc}")
                    cached_tp = None

                tp_res = compute_permutation_shap_explanations(
                    model=cached_tp if cached_tp is not None else tp_model,
                    X_background=bg_df,
                    X_eval=X_test_enc,
                    y_eval=y_test,
                    y_pred_prob=tp_prob,
                    display_data=X_test,
                    background_samples=int(tp_shap_cfg.get("background_samples", 15)),
                    eval_samples=int(tp_shap_cfg.get("eval_samples", 50)),
                    max_evals=int(tp_shap_cfg.get("max_evals", 201)),
                    waterfall_max_evals=int(tp_shap_cfg.get("waterfall_max_evals", 401)),
                    batch_size=int(tp_shap_cfg.get("batch_size", 512)),
                    random_state=seed,
                    cache_path=tp_cache,
                    force=force,
                    model_label=champ_label,
                    regime=champ_key[1],
                )
                if cached_tp is not None:
                    del cached_tp
                    self._release_gpu_memory()
                plot_shap_summary(
                    tp_res["global_explanation"],
                    max_display=15,
                    output_path=str(fig_dir / "shap_tabpfn_summary_beeswarm.png"),
                    title=f"{champ_label} PermutationSHAP Beeswarm - Academic Performance Drivers",
                )
                plot_shap_global_importance(
                    tp_res["global_explanation"],
                    max_display=15,
                    output_path=str(fig_dir / "shap_tabpfn_importance_bar.png"),
                    title=f"{champ_label} Global Feature Importance (Mean |PermutationSHAP|)",
                )
                if tp_res["waterfall_explanation"] is not None:
                    plot_shap_waterfall_cases(
                        tp_res["waterfall_explanation"],
                        y_test.values,
                        tp_prob,
                        output_dir=str(fig_dir),
                        max_display=12,
                        filename_prefix="shap_tabpfn_waterfall_",
                        cases_override=tp_res["waterfall_cases"],
                    )
                logger.info(f"Saved Champion PermutationSHAP figures for {champ_label}.")

                conc_tree_key = None
                for preferred_model in ("xgboost", "random_forest"):
                    for _, r in selection_df.iterrows():
                        cand_tuple = (r["model_key"], r["regime"])
                        if r["model_key"] == preferred_model and cand_tuple in trained_objects:
                            conc_tree_key = cand_tuple
                            break
                    if conc_tree_key is not None:
                        break

                if conc_tree_key is not None:
                    conc_label = f"{MODEL_DISPLAY_NAMES[conc_tree_key[0]]} ({REGIME_DISPLAY_NAMES[conc_tree_key[1]]})"
                    _, tree_shap_values = compute_shap_explanations(
                        trained_objects[conc_tree_key],
                        X_test_enc,
                        display_data=X_test,
                        model_label=f"{conc_label} [Concordance Ref]",
                        regime=conc_tree_key[1],
                    )
                    compute_shap_rank_concordance(
                        shap_a=tree_shap_values,
                        shap_b=tp_res["global_explanation"],
                        model_a_name=f"{MODEL_DISPLAY_NAMES[conc_tree_key[0]]}_{conc_tree_key[1]}",
                        model_b_name=f"TabPFNv3_{champ_key[1]}",
                        output_path=table_dir / "shap_model_concordance.csv",
                    )
            except Exception as e:
                logger.warning(f"Champion TabPFNv3 PermutationSHAP notice: {e}")
        else:
            try:
                shap_target_key = champ_key if (
                    champ_key[0] in ("xgboost", "random_forest") and champ_key in trained_objects
                ) else None
                if shap_target_key is None:
                    for _, r in selection_df.iterrows():
                        cand_tuple = (r["model_key"], r["regime"])
                        if r["model_key"] in ("xgboost", "random_forest") and cand_tuple in trained_objects:
                            shap_target_key = cand_tuple
                            break

                if shap_target_key is not None:
                    shap_model = trained_objects[shap_target_key]
                    _, shap_prob = preds_store[shap_target_key]
                    tree_disp = f"{MODEL_DISPLAY_NAMES[shap_target_key[0]]} ({REGIME_DISPLAY_NAMES[shap_target_key[1]]})"
                    tree_shap_label = f"{MODEL_DISPLAY_NAMES[shap_target_key[0]]}_{shap_target_key[1]}"
                    _, tree_shap_values = compute_shap_explanations(
                        shap_model,
                        X_test_enc,
                        display_data=X_test,
                        model_label=tree_disp,
                        regime=shap_target_key[1],
                    )
                    plot_shap_summary(
                        tree_shap_values, max_display=15, output_path=str(fig_dir / "shap_summary_beeswarm.png")
                    )
                    plot_shap_global_importance(
                        tree_shap_values, max_display=15, output_path=str(fig_dir / "shap_importance_bar.png")
                    )
                    plot_shap_waterfall_cases(
                        tree_shap_values, y_test.values, shap_prob, output_dir=str(fig_dir), max_display=12
                    )
                    logger.info(f"Saved complete Exact TreeSHAP figures for Nested-CV Champion {tree_disp}.")
                else:
                    logger.info("Skipping TreeExplainer SHAP plots (no tree-based model active in current selection).")
            except Exception as e:
                logger.warning(f"SHAP explanation generation notice: {e}")

            if run_opt_in_tabpfn_shap:
                tp_target_key = None
                for cand_key in (("tabpfn", champ_key[1]), ("tabpfn", "unbalanced"), ("tabpfn", "balanced")):
                    if cand_key in trained_objects:
                        tp_target_key = cand_key
                        break
                if tp_target_key is not None:
                    try:
                        tp_model = trained_objects[tp_target_key]
                        _, tp_prob = preds_store[tp_target_key]
                        bg_df = X_train_unbal_enc if tp_target_key[1] == "unbalanced" else X_train_bal_enc
                        tp_cache = processed_dir / f"tabpfn_shap_cache_{tp_target_key[1]}.npz"
                        tp_disp = f"TabPFNv3 ({REGIME_DISPLAY_NAMES[tp_target_key[1]]})"
                        tp_res = compute_permutation_shap_explanations(
                            model=tp_model,
                            X_background=bg_df,
                            X_eval=X_test_enc,
                            y_eval=y_test,
                            y_pred_prob=tp_prob,
                            display_data=X_test,
                            background_samples=int(tp_shap_cfg.get("background_samples", 50)),
                            eval_samples=int(tp_shap_cfg.get("eval_samples", 120)),
                            max_evals=int(tp_shap_cfg.get("max_evals", 601)),
                            waterfall_max_evals=int(tp_shap_cfg.get("waterfall_max_evals", 2001)),
                            batch_size=int(tp_shap_cfg.get("batch_size", 512)),
                            random_state=seed,
                            cache_path=tp_cache,
                            force=force,
                            model_label=tp_disp,
                            regime=tp_target_key[1],
                        )
                        plot_shap_summary(
                            tp_res["global_explanation"],
                            max_display=15,
                            output_path=str(fig_dir / "shap_tabpfn_summary_beeswarm.png"),
                            title=f"{tp_disp} PermutationSHAP Beeswarm - Academic Performance Drivers",
                        )
                        plot_shap_global_importance(
                            tp_res["global_explanation"],
                            max_display=15,
                            output_path=str(fig_dir / "shap_tabpfn_importance_bar.png"),
                            title=f"{tp_disp} Global Feature Importance (Mean |PermutationSHAP|)",
                        )
                        if tp_res["waterfall_explanation"] is not None:
                            plot_shap_waterfall_cases(
                                tp_res["waterfall_explanation"],
                                y_test.values,
                                tp_prob,
                                output_dir=str(fig_dir),
                                max_display=12,
                                filename_prefix="shap_tabpfn_waterfall_",
                                cases_override=tp_res["waterfall_cases"],
                            )
                        if tree_shap_values is not None:
                            compute_shap_rank_concordance(
                                shap_a=tree_shap_values,
                                shap_b=tp_res["global_explanation"],
                                model_a_name=tree_shap_label,
                                model_b_name=f"TabPFNv3_{tp_target_key[1]}",
                                output_path=table_dir / "shap_model_concordance.csv",
                            )
                    except Exception as e:
                        logger.warning(f"Opt-in TabPFNv3 PermutationSHAP notice: {e}")

        logger.info(
            f"Benchmark complete. Nested CV Champion: {champion_info['candidate']} "
            f"({champion_info['primary_metric']}={champion_info['nested_outer_mean_primary']:.4f})."
        )
        return res_df

    def _build_baseline_balancer(self, strategy: str, seed: int) -> DatasetBalancer:
        """Instantiate DatasetBalancer configured for 'smote_nc' or 'ctgan'."""
        base_os_cfg = self.model_cfg.get("baseline_oversamplers", {})
        use_gpu = bool(self.config["execution"].get("use_gpu", True))
        if strategy == "smote_nc":
            sm_cfg = base_os_cfg.get("smote_nc", {})
            return DatasetBalancer(
                strategy="smote_nc",
                k_neighbors=int(sm_cfg.get("k_neighbors", 5)),
                random_state=seed,
            )
        if strategy == "ctgan":
            ct_cfg = base_os_cfg.get("ctgan", {})
            return DatasetBalancer(
                strategy="ctgan",
                epochs=int(ct_cfg.get("epochs", 300)),
                batch_size=int(ct_cfg.get("batch_size", 500)),
                generator_lr=float(ct_cfg.get("generator_lr", 2e-4)),
                discriminator_lr=float(ct_cfg.get("discriminator_lr", 2e-4)),
                pac=int(ct_cfg.get("pac", 10)),
                enable_gpu=bool(ct_cfg.get("cuda", True) and use_gpu),
                random_state=seed,
            )
        raise ValueError(f"Unsupported baseline oversampler strategy: {strategy}")

    def _evaluate_baseline_oversamplers_holdout(
        self,
        train_df: pd.DataFrame,
        X_train_unbal_enc: pd.DataFrame,
        y_train_unbal: pd.Series,
        X_test_enc: pd.DataFrame,
        y_test: pd.Series,
        feature_order: List[str],
        cat_reg: Any,
        encoder_real: FeatureEncoderScaler,
        holdout_models: List[str],
        classifier_cfgs: Dict[str, Dict[str, Any]],
        canonical_params_map: Dict[tuple, Dict[str, Any]],
        resolved_mode: str,
        seed: int,
        force: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[tuple, tuple]]:
        """
        Generate/load SMOTE-NC and CTGAN balanced training splits from `train_selected.parquet`,
        encode with 5-fold OOF parity, reuse the balanced-regime canonical classifier hyperparameters
        from Nested CV, and evaluate once on `test_selected.parquet` at tau=0.50.
        """
        cfg_d = self.config["data"]
        baseline_paths = {
            "smote_nc": cfg_d.get("train_balanced_smote_parquet", "data/processed/train_balanced_smote.parquet"),
            "ctgan": cfg_d.get("train_balanced_ctgan_parquet", "data/processed/train_balanced_ctgan.parquet"),
        }

        rows: List[Dict[str, Any]] = []
        preds_map: Dict[tuple, tuple] = {}

        for strat_key, out_path in baseline_paths.items():
            logger.info(f"=== Holdout Classic Baseline Regime: {REGIME_DISPLAY_NAMES[strat_key]} ===")
            balancer = self._build_baseline_balancer(strategy=strat_key, seed=seed)
            bal_df = balancer.balance_training_data(
                train_df=train_df,
                target_col="target",
                output_path=out_path,
                force=force,
                categorization=cat_reg,
                save_diagnostics=False,
            )

            X_bal_enc, y_bal = self._encode_holdout_balanced_with_oof_parity(
                encoder_real=encoder_real,
                X_train_unbal_enc=X_train_unbal_enc,
                y_train_unbal=y_train_unbal,
                balanced_df=bal_df,
                feature_order=feature_order,
                target_col="target",
                random_state=seed,
            )

            for m_key in holdout_models:
                base_cfg = dict(classifier_cfgs.get(m_key, {}))
                tuned_params = dict(canonical_params_map.get((m_key, "balanced"), {}))
                if m_key == "tabpfn":
                    t_src = "fixed_in_context"
                elif tuned_params:
                    t_src = "ceteris_paribus_tabrep_cv"
                else:
                    t_src = "config_default"

                clf_obj, y_pred, y_prob, m_row = self._fit_and_eval_holdout_model(
                    m_key=m_key,
                    reg_key=strat_key,
                    X_tr_fit=X_bal_enc,
                    y_tr_fit=y_bal,
                    X_test_enc=X_test_enc,
                    y_test=y_test,
                    base_cfg=base_cfg,
                    tuned_params=tuned_params,
                    resolved_mode=resolved_mode,
                    tuning_source=t_src,
                    is_champion=False,
                    optimal_threshold=None,
                    seed=seed,
                )
                if clf_obj is None or y_pred is None or y_prob is None or m_row is None:
                    continue

                rows.append(m_row)
                preds_map[(m_key, strat_key)] = (y_pred, y_prob)
                del clf_obj
                if m_key == "tabpfn":
                    self._release_gpu_memory()

        return rows, preds_map

    def _save_holdout_statistical_tables(
        self,
        y_test: pd.Series,
        holdout_models: List[str],
        preds_store: Dict[tuple, tuple],
        table_dir: Path,
    ) -> None:
        """
        Persist vaulted test-set statistical inference using ONLY 2 tests:
          1. Paired two-sided Wilcoxon signed-rank on per-student Brier error (Full Test N & Class 1 N_1)
          2. Exact McNemar binomial test at tau=0.50 (Class 1 Minority Recall & Full Overall Accuracy)
        Applied across focused comparison blocks with per-block Holm-Bonferroni adjustment:
          - Block A: Unbalanced vs. TabRep Balanced (per model)
          - Block B: SMOTE-NC / CTGAN vs. TabRep Balanced (per model)
          - Block C1: Inter-model pairwise comparisons on Unbalanced
          - Block C2: Inter-model pairwise comparisons on TabRep Balanced
        """
        table_dir.mkdir(parents=True, exist_ok=True)
        comparisons: List[Tuple[str, str, np.ndarray, np.ndarray, str, np.ndarray, np.ndarray]] = []

        def _disp(m_key: str, reg_key: str) -> str:
            return f"{MODEL_DISPLAY_NAMES[m_key]} ({REGIME_DISPLAY_NAMES[reg_key]})"

        for m_key in holdout_models:
            if (m_key, "unbalanced") in preds_store and (m_key, "balanced") in preds_store:
                pred_a, prob_a = preds_store[(m_key, "unbalanced")]
                pred_b, prob_b = preds_store[(m_key, "balanced")]
                comparisons.append((
                    "Block A: TabRep vs Unbalanced",
                    _disp(m_key, "unbalanced"), prob_a, pred_a,
                    _disp(m_key, "balanced"), prob_b, pred_b,
                ))

        for base_reg in ("smote_nc", "ctgan"):
            for m_key in holdout_models:
                if (m_key, base_reg) in preds_store and (m_key, "balanced") in preds_store:
                    pred_a, prob_a = preds_store[(m_key, base_reg)]
                    pred_b, prob_b = preds_store[(m_key, "balanced")]
                    comparisons.append((
                        "Block B: TabRep vs Baselines",
                        _disp(m_key, base_reg), prob_a, pred_a,
                        _disp(m_key, "balanced"), prob_b, pred_b,
                    ))

        inter_model_pairs = [
            ("xgboost", "tabpfn"),
            ("random_forest", "tabpfn"),
            ("random_forest", "xgboost"),
        ]
        for reg_key, block_label in (
            ("unbalanced", "Block C1: Inter-Model (Unbalanced)"),
            ("balanced", "Block C2: Inter-Model (TabRep Balanced)"),
        ):
            for m_a, m_b in inter_model_pairs:
                if (m_a, reg_key) in preds_store and (m_b, reg_key) in preds_store:
                    pred_a, prob_a = preds_store[(m_a, reg_key)]
                    pred_b, prob_b = preds_store[(m_b, reg_key)]
                    comparisons.append((
                        block_label,
                        _disp(m_a, reg_key), prob_a, pred_a,
                        _disp(m_b, reg_key), prob_b, pred_b,
                    ))

        if comparisons:
            out_path = table_dir / "holdout_statistical_tests.csv"
            compute_holdout_two_test_blocks(
                y_true=y_test.values,
                comparisons=comparisons,
                output_path=str(out_path),
            )
