"""
Leakage-free tabular preprocessing pipeline.
Fits imputers, scalers, and encoders strictly on the training partition:
- NativeImputer: Preserves survey-native types (strings for nominals, floats/ints for numericals/ordinals)
  for continuous-manifold generative modeling (TabRep-Flow).
- FeatureEncoderScaler: Cross-fitted out-of-fold TargetEncoder and Robust/StandardScaler for classifiers.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from .encoders import build_categorical_encoder
from .cleaner import FeatureCategorization

logger = logging.getLogger(__name__)

_SUPERVISED_STRATEGIES = {"target_encoder", "target", "catboost"}
_VALID_SCALERS = {"robust", "standard"}


def _resolve_and_validate_columns(
    X_df: pd.DataFrame,
    categorization: Optional[FeatureCategorization],
    nominal_cols: Optional[List[str]],
    numerical_cols: Optional[List[str]],
) -> Tuple[List[str], List[str]]:
    """Resolve nominal and numerical column partitions and reject overlap or unassigned columns."""
    if categorization is not None:
        nom_cols = [c for c in categorization.nominal_cols if c in X_df.columns]
        num_cols = [c for c in categorization.numerical_cols if c in X_df.columns]
    elif nominal_cols is None and numerical_cols is None:
        nom_cols = [c for c in X_df.columns if not np.issubdtype(X_df[c].dtype, np.number)]
        num_cols = [c for c in X_df.columns if np.issubdtype(X_df[c].dtype, np.number)]
    else:
        nom_cols = list(nominal_cols) if nominal_cols is not None else []
        num_cols = list(numerical_cols) if numerical_cols is not None else []

    overlap = set(nom_cols).intersection(set(num_cols))
    if overlap:
        raise ValueError(f"Columns assigned to both nominal and numerical types: {list(overlap)}")

    assigned = set(nom_cols + num_cols)
    unassigned = [c for c in X_df.columns if c not in assigned]
    if unassigned:
        raise ValueError(
            f"Unassigned columns found in input data: {unassigned}. "
            f"All features must be categorized as nominal or numerical."
        )
    return nom_cols, num_cols


class NativeImputer(BaseEstimator, TransformerMixin):
    """
    Survey-native imputer estimated strictly on training data.
    Imputes nominal missing values with a dedicated categorical token (default 'MISSING')
    and numerical/ordinal/binary missing values with the training-split median (or mean).
    """

    def __init__(
        self,
        nominal_cols: Optional[List[str]] = None,
        numerical_cols: Optional[List[str]] = None,
        categorization: Optional[FeatureCategorization] = None,
        numerical_strategy: str = "median",
        nominal_missing_token: str = "MISSING",
    ):
        self.nominal_cols = nominal_cols
        self.numerical_cols = numerical_cols
        self.categorization = categorization
        self.numerical_strategy = numerical_strategy
        self.nominal_missing_token = nominal_missing_token

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "NativeImputer":
        X_df = X.copy()
        self.feature_names_in_ = X_df.columns.tolist()
        self.nominal_cols_, self.numerical_cols_ = _resolve_and_validate_columns(
            X_df, self.categorization, self.nominal_cols, self.numerical_cols
        )

        if self.numerical_strategy not in ("median", "mean"):
            raise ValueError(f"Unsupported numerical_strategy '{self.numerical_strategy}'. Use 'median' or 'mean'.")

        self.medians_: Dict[str, float] = {}
        for c in self.numerical_cols_:
            if c in X_df.columns:
                val = X_df[c].median() if self.numerical_strategy == "median" else X_df[c].mean()
                self.medians_[c] = float(val) if not pd.isna(val) else 0.0

        logger.info(
            f"NativeImputer fit: {len(self.numerical_cols_)} numerical/discrete features "
            f"({self.numerical_strategy} imputed), {len(self.nominal_cols_)} nominal features "
            f"('{self.nominal_missing_token}' category imputed)."
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy()
        for c in self.nominal_cols_:
            if c in X_df.columns:
                X_df[c] = X_df[c].fillna(self.nominal_missing_token).astype(str)
            else:
                X_df[c] = self.nominal_missing_token

        for c in self.numerical_cols_:
            if c in X_df.columns:
                med = self.medians_.get(c, 0.0)
                X_df[c] = X_df[c].fillna(med)
            else:
                X_df[c] = self.medians_.get(c, 0.0)

        base_cols = getattr(self, "feature_names_in_", X.columns.tolist())
        expected_order = [c for c in base_cols if c in X_df.columns] + [
            c for c in X_df.columns if c not in base_cols
        ]
        return X_df[expected_order]


class FeatureEncoderScaler(BaseEstimator, TransformerMixin):
    """
    Applies cross-fitted out-of-fold TargetEncoder (on nominal categories) and
    RobustScaler/StandardScaler (on numerical, ordinal, and binary features).
    """

    def __init__(
        self,
        categorical_strategy: str = "target_encoder",
        scaler_type: str = "robust",
        target_encoder_smoothing: float = 10.0,
        nominal_cols: Optional[List[str]] = None,
        numerical_cols: Optional[List[str]] = None,
        categorization: Optional[FeatureCategorization] = None,
        random_state: int = 42,
    ):
        self.categorical_strategy = categorical_strategy
        self.scaler_type = scaler_type
        self.target_encoder_smoothing = target_encoder_smoothing
        self.nominal_cols = nominal_cols
        self.numerical_cols = numerical_cols
        self.categorization = categorization
        self.random_state = random_state

    def _build_scaler(self):
        scaler_key = str(self.scaler_type).lower()
        if scaler_key not in _VALID_SCALERS:
            raise ValueError(
                f"Unsupported scaler_type '{self.scaler_type}'. Expected one of {sorted(_VALID_SCALERS)}."
            )
        return RobustScaler() if scaler_key == "robust" else StandardScaler()

    def _resolve_target_cv(self, y: Optional[pd.Series]) -> int:
        if y is None:
            return 5
        counts = pd.Series(y).value_counts()
        min_count = int(counts.min()) if len(counts) > 0 else 5
        return max(2, min(5, min_count))

    def _wrap_encoded_categorical(self, encoded_cat, index: pd.Index) -> pd.DataFrame:
        if isinstance(encoded_cat, pd.DataFrame):
            out = encoded_cat.copy()
            out.index = index
            return out
        arr = np.asarray(encoded_cat)
        if hasattr(self.encoder_, "get_feature_names_out"):
            encoded_cols = [str(c) for c in self.encoder_.get_feature_names_out(self.nominal_cols_)]
        elif arr.ndim == 2 and arr.shape[1] == len(self.nominal_cols_):
            encoded_cols = list(self.nominal_cols_)
        else:
            encoded_cols = [f"cat_{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=encoded_cols, index=index)

    def _fitted_center_for_index(self, col_idx: int) -> float:
        centers = getattr(self.scaler_, "center_", None)
        if centers is None:
            centers = getattr(self.scaler_, "mean_", None)
        if centers is None or col_idx >= len(centers):
            return 0.0
        val = float(centers[col_idx])
        return val if np.isfinite(val) else 0.0

    def _finalize_frame(self, dfs: List[pd.DataFrame], fallback_cols: List[str]) -> pd.DataFrame:
        if not dfs:
            raise ValueError("No features available to transform.")
        transformed_df = pd.concat(dfs, axis=1)
        base_cols = getattr(self, "feature_names_in_", fallback_cols)
        expected_order = [c for c in base_cols if c in transformed_df.columns] + [
            c for c in transformed_df.columns if c not in base_cols
        ]
        return transformed_df[expected_order]

    def _prepare_fit(self, X: pd.DataFrame, y: Optional[pd.Series]) -> pd.DataFrame:
        X_df = X.copy()
        self.feature_names_in_ = X_df.columns.tolist()
        self.nominal_cols_, self.numerical_cols_ = _resolve_and_validate_columns(
            X_df, self.categorization, self.nominal_cols, self.numerical_cols
        )
        self.scaler_ = self._build_scaler()
        self.encoder_ = None
        self.oof_cat_encoders_: List[Any] = []

        if self.nominal_cols_ and self.categorical_strategy.lower() in _SUPERVISED_STRATEGIES and y is None:
            raise ValueError(
                f"FeatureEncoderScaler(categorical_strategy='{self.categorical_strategy}') "
                f"requires target Series y during fit/fit_transform."
            )

        if self.numerical_cols_:
            self.scaler_.fit(X_df[self.numerical_cols_].values)

        if self.nominal_cols_:
            self.encoder_ = build_categorical_encoder(
                strategy=self.categorical_strategy,
                cols=self.nominal_cols_,
                smoothing=self.target_encoder_smoothing,
                cv=self._resolve_target_cv(y),
                random_state=self.random_state,
            )
        return X_df

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureEncoderScaler":
        X_df = self._prepare_fit(X, y)
        if self.nominal_cols_:
            nom_df = X_df[self.nominal_cols_].astype(str)
            if y is not None:
                self.encoder_.fit(nom_df, y)
            else:
                self.encoder_.fit(nom_df)
        return self

    def _scale_numerical(self, X_df: pd.DataFrame) -> Optional[pd.DataFrame]:
        if not self.numerical_cols_:
            return None
        for idx, c in enumerate(self.numerical_cols_):
            if c not in X_df.columns:
                X_df[c] = self._fitted_center_for_index(idx)
        scaled_num = self.scaler_.transform(X_df[self.numerical_cols_].values)
        return pd.DataFrame(scaled_num, columns=self.numerical_cols_, index=X_df.index)

    def _prepare_nominal(self, X_df: pd.DataFrame) -> pd.DataFrame:
        for c in self.nominal_cols_:
            if c not in X_df.columns:
                X_df[c] = "MISSING"
        return X_df[self.nominal_cols_].astype(str)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy()
        dfs: List[pd.DataFrame] = []

        num_df = self._scale_numerical(X_df)
        if num_df is not None:
            dfs.append(num_df)

        if self.nominal_cols_:
            nom_df = self._prepare_nominal(X_df)
            encoded_cat = self.encoder_.transform(nom_df)
            dfs.append(self._wrap_encoded_categorical(encoded_cat, index=X_df.index))

        return self._finalize_frame(dfs, fallback_cols=X.columns.tolist())

    def transform_synthetic_oof(
        self,
        X: pd.DataFrame,
        random_state: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Encode synthetic minority rows using the exact same K fold-specific OOF target encoders
        fitted on real rows during `fit_transform()`. This eliminates the train-time support
        mismatch where real rows receive K-fold OOF floats while synthetic (100% Class 1) and
        test rows both receive exact full-data `.transform()` floats.
        """
        oof_encs = getattr(self, "oof_cat_encoders_", None)
        if not oof_encs or not self.nominal_cols_ or len(X) == 0:
            return self.transform(X)

        X_df = X.copy()
        dfs: List[pd.DataFrame] = []

        num_df = self._scale_numerical(X_df)
        if num_df is not None:
            dfs.append(num_df)

        nom_df = self._prepare_nominal(X_df)
        n_rows = len(nom_df)
        n_folds = len(oof_encs)
        seed = self.random_state if random_state is None else int(random_state)
        fold_ids = np.arange(n_rows, dtype=int) % n_folds
        np.random.RandomState(seed).shuffle(fold_ids)

        sample_out = np.asarray(oof_encs[0].transform(nom_df.iloc[:1]), dtype=np.float64)
        oof_syn_arr = np.empty((n_rows, sample_out.shape[1]), dtype=np.float64)
        for k, enc_k in enumerate(oof_encs):
            mask = fold_ids == k
            if np.any(mask):
                oof_syn_arr[mask] = np.asarray(enc_k.transform(nom_df.iloc[mask]), dtype=np.float64)

        dfs.append(self._wrap_encoded_categorical(oof_syn_arr, index=X_df.index))
        return self._finalize_frame(dfs, fallback_cols=X.columns.tolist())

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Fit scaler & categorical encoder and return encoded training features.
        For `target_encoder`, computes explicit K-fold StratifiedKFold OOF encodings on real rows
        and retains the K fold-specific encoders (`oof_cat_encoders_`) so synthetic rows can be
        encoded on the exact same OOF support via `transform_synthetic_oof()`, while `encoder_`
        is fitted on 100% of real rows for held-out test `.transform()`.
        """
        X_df = self._prepare_fit(X, y)
        dfs: List[pd.DataFrame] = []

        if self.numerical_cols_:
            scaled_num = self.scaler_.transform(X_df[self.numerical_cols_].values)
            dfs.append(pd.DataFrame(scaled_num, columns=self.numerical_cols_, index=X_df.index))

        if self.nominal_cols_:
            nom_df = X_df[self.nominal_cols_].astype(str)
            if self.categorical_strategy.lower() == "target_encoder" and y is not None:
                y_arr = pd.Series(y).reset_index(drop=True).astype(int).values
                cv_folds = self._resolve_target_cv(y)
                self.encoder_.fit(nom_df, y_arr)

                skf = StratifiedKFold(
                    n_splits=cv_folds,
                    shuffle=True,
                    random_state=self.random_state,
                )
                oof_arr: Optional[np.ndarray] = None
                self.oof_cat_encoders_ = []
                for tr_idx, val_idx in skf.split(nom_df, y_arr):
                    enc_k = build_categorical_encoder(
                        strategy=self.categorical_strategy,
                        cols=self.nominal_cols_,
                        smoothing=self.target_encoder_smoothing,
                        cv=cv_folds,
                        random_state=self.random_state,
                    )
                    enc_k.fit(nom_df.iloc[tr_idx], y_arr[tr_idx])
                    val_enc = np.asarray(enc_k.transform(nom_df.iloc[val_idx]), dtype=np.float64)
                    if oof_arr is None:
                        oof_arr = np.empty((len(nom_df), val_enc.shape[1]), dtype=np.float64)
                    oof_arr[val_idx] = val_enc
                    self.oof_cat_encoders_.append(enc_k)
                encoded_cat = oof_arr
            elif y is not None:
                encoded_cat = self.encoder_.fit_transform(nom_df, y)
            else:
                encoded_cat = self.encoder_.fit_transform(nom_df)
            dfs.append(self._wrap_encoded_categorical(encoded_cat, index=X_df.index))

        return self._finalize_frame(dfs, fallback_cols=X.columns.tolist())
