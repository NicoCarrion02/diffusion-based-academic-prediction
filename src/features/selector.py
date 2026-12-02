"""
Feature selection module for high-dimensional PISA tabular data.
Filters missingness, low-variance, ranks by Mutual Information and Tree Importance,
and preserves core socio-economic and psychological PISA domain indices.

Leakage-Prevention Note:
Because 'hybrid_importance' computes Mutual Information and ExtraTrees importances
against target labels y, FeatureSelector MUST be fitted strictly inside each training
split during cross-validation (never once on the pooled CV dataset). An optional
label-independent 'domain_anchors' mode is also provided for predefined-feature ablations.
"""

import logging
from pathlib import Path
from typing import List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier
from src.features.cleaner import _assert_no_leakage_columns, categorize_pisa_features

logger = logging.getLogger(__name__)

# Key PISA domain variables widely established in educational research
DOMAIN_ANCHORS = [
    "ESCS",       # Index of economic, social and cultural status
    "HOMEPOS",    # Home possessions
    "ICTRES",     # ICT resources at home
    "ST004D01T",  # Student gender
    "ANXMAT",     # Mathematics anxiety
    "BELONG",     # Sense of belonging to school
    "DISCLIM",    # Disciplinary climate in mathematics
    "TEACHSUP",   # Teacher support in mathematics
    "MATHMOT",    # Mathematics motivation
    "MATHEFF",    # Mathematics self-efficacy
    "FAMSUP",     # Family support
    "REPEAT",     # Grade repetition
    "IMMIG",      # Immigration status
    "LANGN",      # Language spoken at home
]


class FeatureSelector:
    def __init__(
        self,
        target_k: int = 100,
        max_missing_ratio: float = 0.50,
        variance_threshold: float = 0.005,
        method: str = "hybrid_importance",
        random_state: int = 42,
    ):
        self.target_k = target_k
        self.max_missing_ratio = max_missing_ratio
        self.variance_threshold = variance_threshold
        self.method = method.lower()
        self.random_state = random_state
        self.selected_features_: List[str] = []
        self.feature_scores_: pd.DataFrame = pd.DataFrame()

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        metadata_explorer: Optional[Any] = None,
    ) -> "FeatureSelector":
        """
        Fit feature selection strictly on the provided training split (X, y).
        Supports:
        - 'hybrid_importance' (default): supervised MI + ExtraTrees + Domain Anchors.
        - 'domain_anchors': strictly label-independent predefined PISA anchor subset.
        """
        _assert_no_leakage_columns(X.columns, allow_meta=False)

        if metadata_explorer is None:
            from src.data.metadata_explorer import PISAMetadataExplorer
            metadata_explorer = PISAMetadataExplorer()

        logger.info(f"Initial candidate features: {X.shape[1]} (method='{self.method}')")

        missing_ratios = X.isnull().mean()
        valid_missing = missing_ratios[missing_ratios <= self.max_missing_ratio].index.tolist()
        logger.info(f"Features after <= {self.max_missing_ratio*100}% missingness filter: {len(valid_missing)}")
        X_curr = X[valid_missing].copy()

        reg = categorize_pisa_features(X_curr, metadata_explorer)
        self.categorization_ = reg

        if self.method == "domain_anchors":
            anchors = [a for a in DOMAIN_ANCHORS if a in X_curr.columns]
            if not anchors:
                raise ValueError("No predefined DOMAIN_ANCHORS passed the missingness filter.")
            self.selected_features_ = anchors[: self.target_k]
            self.feature_scores_ = pd.DataFrame({
                "feature": self.selected_features_,
                "mutual_info": np.nan,
                "tree_importance": np.nan,
                "hybrid_score": 1.0,
            })
            logger.info(f"Selected {len(self.selected_features_)} label-independent domain anchor features.")
            return self

        if self.method != "hybrid_importance":
            raise ValueError(f"Unsupported FeatureSelector method '{self.method}'.")
        if y is None:
            raise ValueError("FeatureSelector(method='hybrid_importance') requires target Series y.")

        cat_cols = reg.nominal_cols
        cont_cols = reg.continuous_cols
        ord_cols = reg.ordinal_discrete_cols
        num_cols = reg.numerical_cols

        # Impute continuous features by median and ordinal/binary discrete features by mode
        num_parts = []
        if cont_cols:
            cont_imp = X_curr[cont_cols].fillna(X_curr[cont_cols].median()).fillna(0.0)
            num_parts.append(cont_imp)
        if ord_cols:
            ord_data = {}
            for col in ord_cols:
                modes = X_curr[col].mode(dropna=True)
                fill_val = modes.iloc[0] if len(modes) > 0 else 0.0
                ord_data[col] = X_curr[col].fillna(fill_val)
            num_parts.append(pd.DataFrame(ord_data, index=X_curr.index))

        X_num_imp = pd.concat(num_parts, axis=1)[num_cols] if num_parts else pd.DataFrame(index=X_curr.index)

        # Apply VarianceThreshold strictly to numerical columns
        kept_num_cols: List[str] = list(num_cols)
        if num_cols:
            var_selector = VarianceThreshold(threshold=self.variance_threshold)
            try:
                var_selector.fit(X_num_imp)
                kept_num_cols = X_num_imp.columns[var_selector.get_support()].tolist()
            except Exception as e:
                logger.warning(f"Numerical variance threshold skipped due to: {e}")

        # Filter nominal columns by mode frequency (scale-invariant alternative to VarianceThreshold)
        kept_cat_cols: List[str] = []
        cat_data = {}
        max_mode_freq = 1.0 - self.variance_threshold
        for col in cat_cols:
            filled_s = X_curr[col].fillna("MISSING").astype(str)
            vc = filled_s.value_counts(normalize=True)
            if len(vc) >= 2 and float(vc.iloc[0]) <= max_mode_freq:
                kept_cat_cols.append(col)
                cat_data[col] = pd.factorize(filled_s)[0]
        X_cat_encoded = pd.DataFrame(cat_data, index=X_curr.index)

        X_numeric_all = pd.concat(
            [X_num_imp[kept_num_cols] if kept_num_cols else pd.DataFrame(index=X_curr.index), X_cat_encoded],
            axis=1,
        )
        if X_numeric_all.shape[1] == 0:
            raise ValueError("No features remained after variance and mode-frequency filtering.")

        logger.info(
            f"Features after variance/mode-frequency filter (threshold={self.variance_threshold}): "
            f"{X_numeric_all.shape[1]} ({len(kept_num_cols)} numerical, {len(kept_cat_cols)} nominal)"
        )

        logger.info("Computing Mutual Information scores...")
        discrete_set = set(kept_cat_cols + [c for c in ord_cols if c in kept_num_cols])
        discrete_mask = np.array([col in discrete_set for col in X_numeric_all.columns])

        # Encode discrete ordinal/binary columns as integer category codes for exact discrete MI
        X_mi = X_numeric_all.copy()
        for col in ord_cols:
            if col in X_mi.columns:
                X_mi[col] = pd.factorize(X_mi[col])[0]

        mi_scores = mutual_info_classif(
            X_mi,
            y,
            discrete_features=discrete_mask,
            random_state=self.random_state,
            n_neighbors=5,
        )
        mi_series = pd.Series(mi_scores, index=X_numeric_all.columns)
        mi_norm = (mi_series - mi_series.min()) / (mi_series.max() - mi_series.min() + 1e-9)

        logger.info("Computing Tree-based importance scores...")
        tree_model = ExtraTreesClassifier(n_estimators=100, max_depth=12, random_state=self.random_state, n_jobs=-1)
        tree_model.fit(X_numeric_all, y)
        tree_series = pd.Series(tree_model.feature_importances_, index=X_numeric_all.columns)
        tree_norm = (tree_series - tree_series.min()) / (tree_series.max() - tree_series.min() + 1e-9)

        hybrid_score = 0.5 * mi_norm + 0.5 * tree_norm

        scores_df = pd.DataFrame({
            "feature": X_numeric_all.columns,
            "mutual_info": mi_series.values,
            "tree_importance": tree_series.values,
            "hybrid_score": hybrid_score.values,
        }).sort_values(by="hybrid_score", ascending=False).reset_index(drop=True)

        self.feature_scores_ = scores_df

        top_candidates = scores_df["feature"].tolist()
        score_rank = {feat: idx for idx, feat in enumerate(top_candidates)}

        present_anchors = sorted(
            [a for a in DOMAIN_ANCHORS if a in score_rank],
            key=lambda f: score_rank[f],
        )
        selected_set = set(present_anchors[: self.target_k])

        for feat in top_candidates:
            if len(selected_set) >= self.target_k:
                break
            selected_set.add(feat)

        sorted_selected_df = scores_df[scores_df["feature"].isin(selected_set)].sort_values(
            by="hybrid_score", ascending=False
        )
        self.selected_features_ = sorted_selected_df["feature"].tolist()[: self.target_k]
        logger.info(f"Selected {len(self.selected_features_)} features sorted by hybrid score.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select fitted feature columns from dataframe."""
        if not self.selected_features_:
            raise ValueError("FeatureSelector is not fitted yet.")
        missing_in_X = [col for col in self.selected_features_ if col not in X.columns]
        if missing_in_X:
            logger.warning(f"{len(missing_in_X)} selected features not found in X, filling with NaN: {missing_in_X[:5]}")
        return X.reindex(columns=self.selected_features_)

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        metadata_explorer: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Fit selector on (X, y) and return selected feature subset."""
        return self.fit(X, y, metadata_explorer=metadata_explorer).transform(X)

    def save_scores(self, output_path: str = "outputs/tables/feature_selection_scores.csv") -> Path:
        """Save feature importance scores to CSV."""
        if not self.selected_features_ or self.feature_scores_.empty:
            raise ValueError("FeatureSelector is not fitted yet; cannot save scores.")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.feature_scores_.to_csv(path, index=False)
        logger.info(f"Saved feature scores summary to {path}")
        return path
