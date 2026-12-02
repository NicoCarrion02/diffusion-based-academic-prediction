from .metrics import compute_binary_metrics, evaluate_predictions, format_metrics_table
from .plots import (
    MODEL_CURVE_COLORS,
    plot_roc_curves,
    plot_precision_recall_curves,
    plot_confusion_matrices,
    plot_feature_importances,
)
from .statistical_tests import (
    holm_bonferroni_adjust,
    nadeau_bengio_ttest,
    compute_paired_cv_inference_table,
    compute_holdout_statistical_tests,
)
from .tuning import (
    SplitArtifact,
    NestedFoldCacheManager,
    NestedModelTunerSelector,
    resolve_metric_name,
    find_optimal_threshold,
    encode_balanced_with_oof_parity,
)
from .explainability import (
    compute_shap_explanations,
    compute_permutation_shap_explanations,
    compute_shap_rank_concordance,
    select_contrastive_student_indices,
    plot_shap_summary,
    plot_shap_global_importance,
    plot_shap_waterfall_cases,
)

__all__ = [
    "compute_binary_metrics",
    "evaluate_predictions",
    "format_metrics_table",
    "MODEL_CURVE_COLORS",
    "plot_roc_curves",
    "plot_precision_recall_curves",
    "plot_confusion_matrices",
    "plot_feature_importances",
    "holm_bonferroni_adjust",
    "nadeau_bengio_ttest",
    "compute_paired_cv_inference_table",
    "compute_holdout_statistical_tests",
    "SplitArtifact",
    "NestedFoldCacheManager",
    "NestedModelTunerSelector",
    "resolve_metric_name",
    "find_optimal_threshold",
    "encode_balanced_with_oof_parity",
    "compute_shap_explanations",
    "compute_permutation_shap_explanations",
    "compute_shap_rank_concordance",
    "select_contrastive_student_indices",
    "plot_shap_summary",
    "plot_shap_global_importance",
    "plot_shap_waterfall_cases",
]
