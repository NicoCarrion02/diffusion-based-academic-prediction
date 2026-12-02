"""
Metadata-driven PISA survey code cleaner and feature categorizer.
Cleans declared OECD non-response / missing codes per variable using the official SAS format dictionary
and categorizes features strictly according to the metadata schema.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional
import numpy as np
import pandas as pd

from src.data.metadata_explorer import ADMIN_VARS, PISAMetadataExplorer

logger = logging.getLogger(__name__)

_LEAKAGE_PATTERNS = (
    re.compile(r"^PV\d+", re.IGNORECASE),
    re.compile(r"^W_F", re.IGNORECASE),
)
_ADMIN_VARS_UPPER = {v.upper() for v in ADMIN_VARS}
_META_COLS = {"target", "is_synthetic"}
_VALID_CAT_KEYS = {
    "nominal_cols",
    "ordinal_discrete_cols",
    "continuous_cols",
    "binary_cols",
    "numerical_cols",
    "all_features",
}


def _assert_no_leakage_columns(columns: Iterable[str], allow_meta: bool = False) -> None:
    """Defense-in-depth blocklist rejecting PISA plausible values, survey weights, admin IDs, and meta columns."""
    forbidden: List[str] = []
    for col in columns:
        col_str = str(col)
        col_up = col_str.upper()
        if not allow_meta and col_str in _META_COLS:
            forbidden.append(col_str)
            continue
        if col_up in _ADMIN_VARS_UPPER or "SENWT" in col_up or any(p.search(col_str) for p in _LEAKAGE_PATTERNS):
            forbidden.append(col_str)
    if forbidden:
        raise ValueError(
            f"Forbidden leakage / unmapped or non-analytical columns detected: {sorted(set(forbidden))}"
        )


def _format_nominal_value(val) -> object:
    """Format non-null nominal values as clean categorical strings while preserving NaN for NativeImputer."""
    if val is None or pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return f"CAT_{int(val)}"
    if isinstance(val, (int, np.integer)):
        return f"CAT_{int(val)}"
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return np.nan
        return f"CAT_{int(val)}" if float(val).is_integer() else f"CAT_{float(val):g}"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return np.nan
    return s


@dataclass
class FeatureCategorization:
    nominal_cols: List[str]
    ordinal_discrete_cols: List[str]
    continuous_cols: List[str]
    binary_cols: List[str] = field(default_factory=list)

    def __getitem__(self, key: str):
        if not isinstance(key, str):
            raise TypeError(f"FeatureCategorization keys must be strings, got {type(key).__name__}.")
        if key not in _VALID_CAT_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default) if key in _VALID_CAT_KEYS else default

    @property
    def numerical_cols(self) -> List[str]:
        return self.continuous_cols + self.ordinal_discrete_cols

    @property
    def all_features(self) -> List[str]:
        return self.nominal_cols + self.numerical_cols

    def to_dict(self):
        return {
            "nominal_cols": self.nominal_cols,
            "ordinal_discrete_cols": self.ordinal_discrete_cols,
            "binary_cols": self.binary_cols,
            "continuous_cols": self.continuous_cols,
        }


def clean_pisa_survey_codes(
    df: pd.DataFrame,
    metadata_explorer: Optional[PISAMetadataExplorer] = None,
) -> pd.DataFrame:
    """
    Cleans survey data using the official OECD metadata schema:
    1. Rejects leakage/admin columns via defense-in-depth regex blocklist and metadata check.
    2. Maps format-declared missing/non-response codes to NaN.
    3. Formats non-null nominal values uniformly as categorical tokens while preserving NaN
       so downstream FeatureSelector missingness filtering and NativeImputer operate cleanly.
    """
    if metadata_explorer is None:
        metadata_explorer = PISAMetadataExplorer()

    _assert_no_leakage_columns(df.columns, allow_meta=True)

    df_clean = df.copy()
    cleaned_count = 0

    feature_cols = [c for c in df_clean.columns if c not in _META_COLS]
    schema = metadata_explorer.get_schema_categorization(feature_cols)
    invalid_cols = schema.get("other_cols", [])
    if invalid_cols:
        raise ValueError(
            f"Dataset contains unmapped or non-analytical columns according to metadata: {invalid_cols}"
        )
    nominal_set = set(schema["nominal_cols"])

    for col in df_clean.columns:
        if col in _META_COLS:
            continue

        missing_codes = metadata_explorer.get_missing_codes(col)
        if missing_codes:
            mask = df_clean[col].isin(missing_codes)
            n_mod = int(mask.sum())
            if n_mod > 0:
                df_clean.loc[mask, col] = np.nan
                cleaned_count += n_mod

        if col in nominal_set:
            df_clean[col] = df_clean[col].map(_format_nominal_value)

    logger.info(f"Metadata-driven cleaning complete. Sanitized {cleaned_count} format-declared missing codes to NaN.")
    return df_clean


def categorize_pisa_features(
    df: pd.DataFrame,
    metadata_explorer: Optional[PISAMetadataExplorer] = None,
) -> FeatureCategorization:
    """
    Categorizes features according to the PISA SAS metadata schema:
    - 'nominal_cols': Unordered categorical variables.
    - 'ordinal_discrete_cols': Ordered survey questions / Likert items / discrete quantities.
    - 'binary_cols': 2-level indicator questions.
    - 'continuous_cols': Continuous IRT latent scores and indices.
    """
    if metadata_explorer is None:
        metadata_explorer = PISAMetadataExplorer()

    _assert_no_leakage_columns(df.columns, allow_meta=False)

    cols = list(df.columns)
    schema_dict = metadata_explorer.get_schema_categorization(cols)

    invalid_cols = schema_dict.get("other_cols", [])
    if invalid_cols:
        raise ValueError(
            f"Features contain unmapped or non-analytical columns according to metadata: {invalid_cols}"
        )

    combined_discrete = list(schema_dict["ordinal_discrete_cols"])
    for b in schema_dict["binary_cols"]:
        if b not in combined_discrete:
            combined_discrete.append(b)

    logger.info(
        f"Feature categorization complete: {len(schema_dict['nominal_cols'])} nominal, "
        f"{len(combined_discrete)} discrete ({len(schema_dict['binary_cols'])} binary), "
        f"{len(schema_dict['continuous_cols'])} continuous."
    )

    return FeatureCategorization(
        nominal_cols=schema_dict["nominal_cols"],
        ordinal_discrete_cols=combined_discrete,
        continuous_cols=schema_dict["continuous_cols"],
        binary_cols=schema_dict["binary_cols"],
    )
