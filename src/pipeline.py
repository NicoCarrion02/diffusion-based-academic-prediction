"""
Master pipeline orchestrator for the Academic Prediction Diffusion Project.
Supports execution of individual steps or complete end-to-end runs, with both
automatic (`--mode auto`) and manual (`--mode manual --model ...`) model selection
under a leakage-free Nested Cross-Validation protocol.
All steps are idempotent unless `force=True` (or explicit CLI selection overrides) are passed.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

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
from src.evaluation.statistical_tests import compute_holdout_statistical_tests, holm_bonferroni_adjust
from src.evaluation.tuning import (
    MODEL_DISPLAY_NAMES,
    REGIME_DISPLAY_NAMES,
    NestedFoldCacheManager,
    NestedModelTunerSelector,
    SplitArtifact,
    encode_balanced_with_oof_parity,
    find_optimal_threshold,
)
from src.features.cleaner import categorize_pisa_features, clean_pisa_survey_codes
from src.features.preprocessor import FeatureEncoderScaler, NativeImputer
from src.features.selector import FeatureSelector
from src.models.classifiers.xgboost_classifier import train_xgboost
from src.models.classifiers.random_forest import train_random_forest
from src.models.classifiers.tabpfn_classifier import ensure_env_loaded, is_tabpfn_available, train_tabpfn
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
        Preserve OOF target-encoding parity for real rows inside a balanced holdout split:
        real rows reuse `X_train_unbal_enc` (5-fold OOF), and only synthetic rows
        (`is_synthetic == 1`) call `encoder_real.transform(...)`.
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
        optimal_threshold: float,
        seed: int,
    ) -> Tuple[Optional[Any], Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """Train a single holdout classifier, compute fixed-0.50 metrics, and append tuned-threshold metrics."""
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

        # C25 (Option A): append inner-fold threshold-tuned F1 & Recall alongside fixed-0.50 metrics
        y_pred_tuned = (np.asarray(y_prob, dtype=np.float64) >= float(optimal_threshold)).astype(int)
        tuned_m = compute_binary_metrics(y_test.values, y_pred_tuned, y_prob)
        m_row["optimal_threshold"] = round(float(optimal_threshold), 4)
        m_row["f1_high_performing_tuned_thresh"] = float(tuned_m["f1_high_performing"])
        m_row["recall_high_performing_tuned_thresh"] = float(tuned_m["recall_high_performing"])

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

        # C20: Isolate manual runs under outputs/{tables,figures}/manual/ to protect canonical auto artifacts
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

        # ------------------------------------------------------------------
        # Stage 6A: Leakage-Free Nested CV on full `train.parquet` ONLY
        # ------------------------------------------------------------------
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
            n_trials_by_model=tune_cfg.get("n_trials", {"random_forest": 20, "xgboost": 25, "tabpfn": 30}),
            n_trials_override=n_trials_override,
            evaluate_tabpfn_cv=val_cfg.get("evaluate_tabpfn_cv", False),
            classifier_configs=classifier_cfgs,
            tabpfn_tuning_grid=tune_cfg.get("tabpfn_grid"),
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

        # ------------------------------------------------------------------
        # Stage 6B: Final 100%-Train Refit & Single Vaulted Test Evaluation
        # ------------------------------------------------------------------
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

        # C05 Alt A: Fit FeatureEncoderScaler on observed training rows with OOF balanced-row parity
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

        # Determine holdout model list: in auto mode, also benchmark zero-shot TabPFNv3 on holdout if authenticated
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
                tuning_src = "nested_cv" if (m_key, reg_key) in canonical_params_map else "config_default"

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
                trained_objects[(m_key, reg_key)] = clf_obj
                preds_store[(m_key, reg_key)] = (y_pred, y_prob)

        # Classic oversampling baselines (SMOTE-NC & CTGAN) for benchmark_results.csv
        # and pairwise statistical tests (kept separate from primary ROC/PR, CM, and TreeSHAP figures)
        base_os_cfg = self.model_cfg.get("baseline_oversamplers", {})
        if (
            bool(base_os_cfg.get("enabled", True))
            and "balanced" in active_regimes
            and resolved_mode == "auto"
        ):
            baseline_rows, baseline_preds = self._evaluate_baseline_oversamplers_holdout(
                train_df=train_df,
                X_train_raw_clean=X_train_full,
                y_train_raw_clean=y_train_full,
                X_train_unbal_enc=X_train_unbal_enc,
                y_train_unbal=y_train_unbal,
                X_test_enc=X_test_enc,
                y_test=y_test,
                feature_order=feature_order,
                cat_reg=cat_reg,
                encoder_real=encoder_real,
                holdout_models=holdout_models,
                classifier_cfgs=classifier_cfgs,
                tuner=tuner,
                resolved_mode=resolved_mode,
                table_dir=table_dir,
                seed=seed,
                force=force,
            )
            results.extend(baseline_rows)
            preds_store.update(baseline_preds)

        res_df = format_metrics_table(results, output_path=str(bench_csv))

        # ------------------------------------------------------------------
        # Stage 6C: Independent Vaulted Test-Set Statistical Inference
        # (Exact McNemar + Paired Stratified Bootstrap + Paired Wilcoxon)
        # ------------------------------------------------------------------
        self._save_holdout_statistical_tables(
            y_test=y_test,
            holdout_models=holdout_models,
            preds_store=preds_store,
            table_dir=table_dir,
            seed=seed,
        )

        # ------------------------------------------------------------------
        # Stage 6D: Figures & Champion Tree SHAP Explainability
        # ------------------------------------------------------------------
        fig_dir.mkdir(parents=True, exist_ok=True)
        if models_curves:
            plot_roc_curves(models_curves, str(fig_dir / "roc_curves.png"))
            plot_precision_recall_curves(models_curves, str(fig_dir / "precision_recall_curves.png"))
            plot_confusion_matrices(models_cm, str(fig_dir / "confusion_matrices.png"))
        if rf_importances is not None:
            plot_feature_importances(rf_importances, top_n=20, output_path=str(fig_dir / "feature_importance.png"))

        logger.info("--- Stage 6E: Exact TreeExplainer SHAP on Nested-CV Champion Tree Model ---")
        tree_shap_values = None
        tree_shap_label = "TreeSHAP"
        try:
            shap_target_key = None
            for _, r in selection_df.iterrows():
                cand_tuple = (r["model_key"], r["regime"])
                if r["model_key"] in ("xgboost", "random_forest") and cand_tuple in trained_objects:
                    shap_target_key = cand_tuple
                    break

            if shap_target_key is not None:
                shap_model = trained_objects[shap_target_key]
                _, shap_prob = preds_store[shap_target_key]
                tree_shap_label = f"{MODEL_DISPLAY_NAMES[shap_target_key[0]]}_{shap_target_key[1]}"
                _, tree_shap_values = compute_shap_explanations(
                    shap_model,
                    X_test_enc,
                    display_data=X_test,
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
                logger.info(
                    f"Saved complete SHAP figures for Nested-CV Tree Champion "
                    f"{MODEL_DISPLAY_NAMES[shap_target_key[0]]} ({REGIME_DISPLAY_NAMES[shap_target_key[1]]})."
                )
            else:
                logger.info("Skipping TreeExplainer SHAP plots (no tree-based model active in current selection).")
        except Exception as e:
            logger.warning(f"SHAP explanation generation notice: {e}")

        # ------------------------------------------------------------------
        # Stage 6F (I02 Opt-In): Cached Two-Tier PermutationExplainer for TabPFNv3
        # ------------------------------------------------------------------
        tp_shap_cfg = self.model_cfg.get("explainability", {}).get("tabpfn_shap", {})
        run_tabpfn_shap = bool(enable_tabpfn_shap) or bool(tp_shap_cfg.get("enabled", False))
        if run_tabpfn_shap:
            tp_target_key = None
            for cand_key in (("tabpfn", "balanced"), ("tabpfn", "unbalanced")):
                if cand_key in trained_objects:
                    tp_target_key = cand_key
                    break
            if tp_target_key is not None:
                try:
                    tp_model = trained_objects[tp_target_key]
                    _, tp_prob = preds_store[tp_target_key]
                    bg_df = X_train_unbal_enc if tp_target_key[1] == "unbalanced" else X_train_bal_enc
                    tp_cache = processed_dir / f"tabpfn_shap_cache_{tp_target_key[1]}.npz"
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
                    )
                    plot_shap_summary(
                        tp_res["global_explanation"],
                        max_display=15,
                        output_path=str(fig_dir / "shap_tabpfn_summary_beeswarm.png"),
                        title="TabPFNv3 PermutationSHAP Beeswarm - Academic Performance Drivers",
                    )
                    plot_shap_global_importance(
                        tp_res["global_explanation"],
                        max_display=15,
                        output_path=str(fig_dir / "shap_tabpfn_importance_bar.png"),
                        title="TabPFNv3 Global Feature Importance (Mean |PermutationSHAP|)",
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
            else:
                logger.info("Opt-in TabPFNv3 SHAP requested, but no trained TabPFNv3 model is active.")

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

    def _tune_on_inner_holdout_split(
        self,
        X_train_raw_clean: pd.DataFrame,
        y_train_raw_clean: pd.Series,
        strategy: str,
        tuner: NestedModelTunerSelector,
        seed: int,
    ) -> Dict[str, Dict[str, Any]]:
        """
        C06 (Option A): Leakage-free inner 80/20 stratified tuning strictly inside raw cleaned
        `train.parquet` for classic oversampling baselines (SMOTE-NC / CTGAN).
        Fits FeatureSelector -> NativeImputer -> DatasetBalancer -> FeatureEncoderScaler (with
        C05 OOF parity) strictly on the 80% inner training split, and fits optimal decision
        thresholds strictly on the 20% inner validation split.
        """
        feat_sel_cfg = self.feat_cfg["selection"]
        enc_cfg = self.feat_cfg["encoding"]
        prep_cfg = self.feat_cfg["preprocessing"]
        tune_cfg = self.model_cfg.get("tuning", {})
        inner_val_ratio = float(tune_cfg.get("inner_val_ratio", 0.20))

        X_all = X_train_raw_clean.reset_index(drop=True)
        y_all = y_train_raw_clean.astype(int).reset_index(drop=True)

        sss = StratifiedShuffleSplit(n_splits=1, test_size=inner_val_ratio, random_state=seed)
        in_tr_idx, in_val_idx = next(sss.split(X_all, y_all))

        X_in_tr_raw = X_all.iloc[in_tr_idx].reset_index(drop=True)
        y_in_tr = y_all.iloc[in_tr_idx].reset_index(drop=True)
        X_in_val_raw = X_all.iloc[in_val_idx].reset_index(drop=True)
        y_in_val = y_all.iloc[in_val_idx].reset_index(drop=True)

        has_meta = bool(
            self.explorer is not None
            and getattr(self.explorer, "dictionary", None)
            and len(self.explorer.dictionary) > 0
        )

        # 1. FeatureSelector strictly on 80% inner training split
        sel_inner = FeatureSelector(
            target_k=min(int(feat_sel_cfg["target_k"]), X_in_tr_raw.shape[1]),
            max_missing_ratio=float(feat_sel_cfg["max_missing_ratio"]),
            variance_threshold=float(feat_sel_cfg["variance_threshold"]),
            method=feat_sel_cfg.get("method", "hybrid_importance"),
            random_state=seed + 101,
        )
        sel_inner.fit(X_in_tr_raw, y_in_tr, metadata_explorer=self.explorer if has_meta else None)
        X_in_tr_sel = sel_inner.transform(X_in_tr_raw)
        X_in_val_sel = sel_inner.transform(X_in_val_raw)
        inner_cat = categorize_pisa_features(X_in_tr_sel, self.explorer) if has_meta else None

        # 2. NativeImputer strictly on 80% inner training split
        imp_inner = NativeImputer(
            categorization=inner_cat,
            numerical_strategy=prep_cfg.get("numerical_imputer", "median"),
            nominal_missing_token=prep_cfg.get("nominal_missing_token", "MISSING"),
        )
        X_in_tr_imp = imp_inner.fit_transform(X_in_tr_sel)
        X_in_val_imp = imp_inner.transform(X_in_val_sel)

        # 3. Oversampler strictly on 80% inner training split
        inner_tr_df = X_in_tr_imp.copy()
        inner_tr_df["target"] = y_in_tr.values
        inner_balancer = self._build_baseline_balancer(strategy=strategy, seed=seed + 101)
        inner_bal_df = inner_balancer.balance_training_data(
            train_df=inner_tr_df,
            target_col="target",
            output_path=None,
            force=True,
            categorization=inner_cat,
            save_diagnostics=False,
        )
        syn_inner = inner_bal_df[inner_bal_df["is_synthetic"] == 1]
        X_in_syn_imp = syn_inner[list(X_in_tr_imp.columns)].reset_index(drop=True)
        y_in_syn = syn_inner["target"].astype(int).reset_index(drop=True)

        # 4. FeatureEncoderScaler with C05 Alt A OOF balanced-row parity
        enc_inner = FeatureEncoderScaler(
            categorical_strategy=enc_cfg["categorical_strategy"],
            scaler_type=prep_cfg["scaler"],
            target_encoder_smoothing=enc_cfg["target_encoder_smoothing"],
            categorization=inner_cat,
            random_state=seed + 101,
        )
        X_in_real_enc, y_in_real_c, X_in_bal_enc, y_in_bal_c = encode_balanced_with_oof_parity(
            encoder=enc_inner,
            X_real_imp=X_in_tr_imp,
            y_real=y_in_tr,
            X_syn_imp=X_in_syn_imp,
            y_syn=y_in_syn,
            random_state=seed + 101,
        )
        X_in_val_enc = enc_inner.transform(X_in_val_imp)

        split_art = SplitArtifact(
            split_id=f"holdout_inner_{strategy}",
            X_tr_unbal=X_in_real_enc,
            y_tr_unbal=y_in_real_c,
            X_tr_bal=X_in_bal_enc,
            y_tr_bal=y_in_bal_c,
            X_val=X_in_val_enc,
            y_val=y_in_val,
            selected_features=list(X_in_tr_imp.columns),
            n_nominal=len(enc_inner.nominal_cols_),
            n_numerical=len(enc_inner.numerical_cols_),
        )

        tuned_map: Dict[str, Dict[str, Any]] = {}
        for m_key in ("random_forest", "xgboost"):
            study_seed = seed + (31 if strategy == "smote_nc" else 67)
            best_params, best_score, n_trials_run = tuner._optimize_on_inner_splits(
                model_name=m_key,
                regime="balanced",
                inner_splits=[split_art],
                study_seed=study_seed,
            )
            inner_probs = tuner._predict_proba_on_split(
                model_name=m_key,
                regime="balanced",
                params=best_params,
                split=split_art,
                seed=study_seed,
            )
            opt_thresh, _ = find_optimal_threshold(
                y_in_val.values,
                inner_probs,
                metric=tuner.primary_metric
                if tuner.primary_metric in ("f1_high_performing", "balanced_accuracy")
                else "f1_high_performing",
            )
            tuned_map[m_key] = {
                "best_params": best_params,
                "inner_val_primary_score": best_score,
                "optimal_threshold": opt_thresh,
                "n_trials": n_trials_run,
                "tuning_protocol": "leakage_free_inner_80_20_split_on_raw_train",
            }
            logger.info(
                f"[Inner Holdout Tuning | {REGIME_DISPLAY_NAMES[strategy]} | {MODEL_DISPLAY_NAMES[m_key]}] "
                f"best {tuner.primary_metric}={best_score:.4f} (opt_thresh={opt_thresh:.2f}, {n_trials_run} trials): {best_params}"
            )
        return tuned_map

    def _evaluate_baseline_oversamplers_holdout(
        self,
        train_df: pd.DataFrame,
        X_train_raw_clean: pd.DataFrame,
        y_train_raw_clean: pd.Series,
        X_train_unbal_enc: pd.DataFrame,
        y_train_unbal: pd.Series,
        X_test_enc: pd.DataFrame,
        y_test: pd.Series,
        feature_order: List[str],
        cat_reg: Any,
        encoder_real: FeatureEncoderScaler,
        holdout_models: List[str],
        classifier_cfgs: Dict[str, Dict[str, Any]],
        tuner: NestedModelTunerSelector,
        resolved_mode: str,
        table_dir: Path,
        seed: int,
        force: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[tuple, tuple]]:
        """
        Generate/load SMOTE-NC and CTGAN balanced training splits from `train_selected.parquet`,
        tune RF/XGB via leakage-free inner 80/20 split strictly on raw cleaned `train.parquet`,
        refit on 100% balanced training data with C05 OOF parity, and evaluate ONCE on `test_selected.parquet`.
        """
        cfg_d = self.config["data"]
        baseline_paths = {
            "smote_nc": cfg_d.get("train_balanced_smote_parquet", "data/processed/train_balanced_smote.parquet"),
            "ctgan": cfg_d.get("train_balanced_ctgan_parquet", "data/processed/train_balanced_ctgan.parquet"),
        }

        baseline_hp_path = table_dir / "baseline_oversampler_hyperparameters.json"
        if not force and baseline_hp_path.exists():
            with open(baseline_hp_path, "r", encoding="utf-8") as f:
                saved_hp = json.load(f)
        else:
            saved_hp = {}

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

            if strat_key not in saved_hp or force:
                saved_hp[strat_key] = self._tune_on_inner_holdout_split(
                    X_train_raw_clean=X_train_raw_clean,
                    y_train_raw_clean=y_train_raw_clean,
                    strategy=strat_key,
                    tuner=tuner,
                    seed=seed,
                )

            for m_key in holdout_models:
                base_cfg = dict(classifier_cfgs.get(m_key, {}))
                tuned_info = saved_hp.get(strat_key, {}).get(m_key, {})
                tuned_params = tuned_info.get("best_params", {}) if isinstance(tuned_info, dict) else {}
                opt_thresh = float(tuned_info.get("optimal_threshold", 0.50)) if isinstance(tuned_info, dict) else 0.50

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
                    tuning_source="inner_holdout_tpe" if tuned_params else "config_default",
                    is_champion=False,
                    optimal_threshold=opt_thresh,
                    seed=seed,
                )
                if clf_obj is None or y_pred is None or y_prob is None or m_row is None:
                    continue

                rows.append(m_row)
                preds_map[(m_key, strat_key)] = (y_pred, y_prob)

        table_dir.mkdir(parents=True, exist_ok=True)
        with open(baseline_hp_path, "w", encoding="utf-8") as f:
            json.dump(saved_hp, f, indent=2, default=str)
        logger.info(f"Saved baseline oversampler hyperparameters to: {baseline_hp_path}")
        return rows, preds_map

    @staticmethod
    def _recompute_table_holm_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Re-apply Holm-Bonferroni adjustment across the full concatenated holdout comparison table."""
        out = df.copy()
        for raw_col, holm_col in (
            ("bootstrap_p_two_sided", "bootstrap_p_holm"),
            ("mcnemar_exact_pvalue", "mcnemar_pvalue_holm"),
            ("wilcoxon_pvalue", "wilcoxon_pvalue_holm"),
        ):
            if raw_col in out.columns:
                out[holm_col] = holm_bonferroni_adjust(out[raw_col].to_numpy(dtype=np.float64))
        return out

    def _save_holdout_statistical_tables(
        self,
        y_test: pd.Series,
        holdout_models: List[str],
        preds_store: Dict[tuple, tuple],
        table_dir: Path,
        seed: int,
    ) -> None:
        """
        Persist vaulted test-set statistical inference tables (Exact McNemar + Paired Stratified Bootstrap
        + Paired Wilcoxon Signed-Rank on dedicated Brier Score rows + Holm-Bonferroni adjustments):
        1. `holdout_statistical_tests.csv`: Primary comparison (Unbalanced vs. TabRep Balanced).
        2. `holdout_baseline_comparisons.csv`: Pairwise comparisons involving SMOTE-NC and CTGAN.
        """
        table_dir.mkdir(parents=True, exist_ok=True)
        primary_frames: List[pd.DataFrame] = []
        for m_key in holdout_models:
            if (m_key, "unbalanced") in preds_store and (m_key, "balanced") in preds_store:
                pred_u, prob_u = preds_store[(m_key, "unbalanced")]
                pred_b, prob_b = preds_store[(m_key, "balanced")]
                primary_frames.append(
                    compute_holdout_statistical_tests(
                        y_true=y_test.values,
                        probs_unbal=prob_u,
                        preds_unbal=pred_u,
                        probs_bal=prob_b,
                        preds_bal=pred_b,
                        model_name=MODEL_DISPLAY_NAMES[m_key],
                        n_bootstrap=2000,
                        random_state=seed,
                        output_path=None,
                        regime_a_name=REGIME_DISPLAY_NAMES["unbalanced"],
                        regime_b_name=REGIME_DISPLAY_NAMES["balanced"],
                    )
                )
        if primary_frames:
            primary_df = self._recompute_table_holm_columns(pd.concat(primary_frames, ignore_index=True))
            out_primary = table_dir / "holdout_statistical_tests.csv"
            primary_df.to_csv(out_primary, index=False)
            logger.info(f"Saved held-out Exact McNemar, Bootstrap & Wilcoxon table to: {out_primary}")

        comparison_pairs = [
            ("unbalanced", "smote_nc"),
            ("unbalanced", "ctgan"),
            ("smote_nc", "balanced"),
            ("ctgan", "balanced"),
        ]
        comp_frames: List[pd.DataFrame] = []
        for reg_a, reg_b in comparison_pairs:
            for m_key in holdout_models:
                if (m_key, reg_a) in preds_store and (m_key, reg_b) in preds_store:
                    pred_a, prob_a = preds_store[(m_key, reg_a)]
                    pred_b, prob_b = preds_store[(m_key, reg_b)]
                    comp_frames.append(
                        compute_holdout_statistical_tests(
                            y_true=y_test.values,
                            probs_unbal=prob_a,
                            preds_unbal=pred_a,
                            probs_bal=prob_b,
                            preds_bal=pred_b,
                            model_name=MODEL_DISPLAY_NAMES[m_key],
                            n_bootstrap=2000,
                            random_state=seed,
                            output_path=None,
                            regime_a_name=REGIME_DISPLAY_NAMES[reg_a],
                            regime_b_name=REGIME_DISPLAY_NAMES[reg_b],
                        )
                    )
        if comp_frames:
            comp_df = self._recompute_table_holm_columns(pd.concat(comp_frames, ignore_index=True))
            out_comp = table_dir / "holdout_baseline_comparisons.csv"
            comp_df.to_csv(out_comp, index=False)
            logger.info(f"Saved held-out baseline pairwise statistical comparison table to: {out_comp}")
