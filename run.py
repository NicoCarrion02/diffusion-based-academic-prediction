"""
Entry point for the academic performance prediction pipeline.

Architecture & Design Principles:
    - Flow-Matching Diffusion (TabRep-Flow): Continuous-time generative modeling is
      employed to balance minority high-performing student cohorts on mixed tabular
      survey data, preserving multi-modal feature correlations.
    - Leakage Prevention: Nested Cross-Validation ensures diffusion models and
      hyperparameter tuning are executed strictly within outer training folds.
      The vaulted test set remains isolated until final evaluation.

Pipeline Stages & Artifact Dependencies:
    1. download:  Fetches OECD PISA 2022 raw archive to data/raw/
    2. convert:   Converts SAS7BDAT dataset to data/interim/pisa_2022.parquet
    3. metadata:  Extracts OECD codebook dictionary to data/interim/metadata_dictionary.json
    4. prepare:   Filters Argentina cohort and outputs data/processed/train.parquet, test.parquet
    5. select:    Executes mutual information selection -> data/processed/selected_features.json
    6. diffusion: Generates synthetic holdout balanced split -> data/processed/train_balanced_tabrep.parquet
    7. benchmark: Conducts nested CV evaluation and writes metrics to outputs/tables/ and outputs/figures/

Environment Prerequisites:
    - TABPFN_TOKEN or HF_TOKEN in environment or .env for TabPFN classifier execution.
    - CUDA-compatible GPU recommended for TabRep-Flow training and TabPFN inference.

Usage:
    # Complete pipeline execution (Nested CV model selection across all candidates)
    python run.py --step all

    # Granular pipeline stage execution
    python run.py --step download
    python run.py --step convert
    python run.py --step metadata
    python run.py --step prepare
    python run.py --step select
    python run.py --step diffusion
    python run.py --step benchmark

    # Manual model tuning and evaluation
    python run.py --step benchmark --mode manual --model xgboost --regime both --metric f1_high_performing
    python run.py --step benchmark --mode manual --model random_forest --regime balanced --n-trials 20
    python run.py --step benchmark --mode manual --model tabpfn --regime both
"""

import argparse
import logging
from src.pipeline import MasterPipeline

logger = logging.getLogger("MAIN")


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Construct command-line interface parser with categorized argument groups.

    Returns:
        argparse.ArgumentParser: Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Prediction of Student Academic Performance Using Diffusion Models (PISA 2022)"
    )

    # 1. Execution Flow Controls
    flow_group = parser.add_argument_group("Execution Flow Controls")
    flow_group.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["download", "convert", "metadata", "prepare", "select", "diffusion", "benchmark", "all"],
        help="Pipeline step to execute (default: 'all')",
    )
    flow_group.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation of steps, ignoring cached files",
    )

    # 2. Pipeline Configuration Paths
    config_group = parser.add_argument_group("Pipeline Configuration Paths")
    config_group.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to pipeline configuration file",
    )
    config_group.add_argument(
        "--features",
        type=str,
        default="configs/features.yaml",
        help="Path to features configuration file",
    )
    config_group.add_argument(
        "--models",
        type=str,
        default="configs/models.yaml",
        help="Path to models configuration file",
    )

    # 3. Benchmark & Model Tuning Options
    tuning_group = parser.add_argument_group("Benchmark & Model Tuning Options")
    tuning_group.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["auto", "manual"],
        help="Model selection mode: 'auto' (rank all candidates) or 'manual' (requires --model)",
    )
    tuning_group.add_argument(
        "--model",
        type=str,
        nargs="+",
        default=None,
        choices=["random_forest", "xgboost", "tabpfn"],
        help="Model(s) to tune and evaluate (required when --mode manual)",
    )
    tuning_group.add_argument(
        "--regime",
        type=str,
        default=None,
        choices=["both", "unbalanced", "balanced"],
        help="Training class balance regime(s) to evaluate (default: resolved from models configuration)",
    )
    tuning_group.add_argument(
        "--metric",
        type=str,
        default=None,
        choices=[
            "f1_high_performing",
            "balanced_accuracy",
            "pr_auc",
            "roc_auc",
            "recall_high_performing",
        ],
        help="Primary validation metric for tuning and top-performing model selection",
    )
    tuning_group.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override number of Optuna trials per model during inner nested CV tuning",
    )
    tuning_group.add_argument(
        "--no-tune",
        action="store_true",
        help="Disable inner hyperparameter search and evaluate baseline configurations directly",
    )

    return parser


def main() -> None:
    """
    Parse arguments, initialize MasterPipeline, and dispatch requested pipeline steps.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.step in ("benchmark", "all") and args.mode == "manual" and not args.model:
        parser.error("--mode manual requires at least one --model: {random_forest, xgboost, tabpfn}.")

    pipeline = MasterPipeline(
        config_path=args.config,
        features_path=args.features,
        models_path=args.models,
    )

    logger.info(
        f"Executing pipeline with step='{args.step}', force={args.force}, "
        f"mode={args.mode or 'config'}, model={args.model or 'config'}"
    )

    def execute_step(step_name: str) -> None:
        if step_name == "download":
            pipeline.run_download()
        elif step_name == "convert":
            pipeline.run_convert(force=args.force)
        elif step_name == "metadata":
            pipeline.run_metadata_dictionary(force=args.force)
        elif step_name == "prepare":
            pipeline.run_prepare(force=args.force)
        elif step_name == "select":
            pipeline.run_feature_selection(force=args.force)
        elif step_name == "diffusion":
            pipeline.run_diffusion_balancing(force=args.force)
        elif step_name == "benchmark":
            results = pipeline.run_benchmark(
                force=args.force,
                mode=args.mode,
                selected_models=args.model,
                regime=args.regime,
                primary_metric=args.metric,
                n_trials_override=args.n_trials,
                no_tune=args.no_tune,
            )
            if results is None or (hasattr(results, "empty") and results.empty):
                logger.error("Benchmark failed: no models evaluated or empty results returned.")
                raise RuntimeError("Benchmark execution failed to produce valid evaluation results.")

    pipeline_steps = ["download", "convert", "metadata", "prepare", "select", "diffusion", "benchmark"]
    if args.step == "all":
        for step in pipeline_steps:
            execute_step(step)
    else:
        execute_step(args.step)

    logger.info("Command completed successfully.")


if __name__ == "__main__":
    main()
