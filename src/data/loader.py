"""
PISA data loader, country filtering, target binarization, and stratified split.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import pyarrow.dataset as ds
from sklearn.model_selection import train_test_split

from src.data.metadata_explorer import PISAMetadataExplorer

logger = logging.getLogger(__name__)


def _atomic_write_parquet(df: pd.DataFrame, dest_path: Path) -> None:
    """Write a DataFrame to Parquet atomically via a sibling .tmp file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: Dict[str, Any], dest_path: Path) -> None:
    """Write a JSON payload atomically via a sibling .tmp file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        tmp_path.replace(dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _compute_split_fingerprint(
    country_code: str,
    target_col: str,
    threshold: float,
    test_size: float,
    random_state: int,
    stratify: bool,
    parquet_file: Path,
    analytical_cols: List[str],
) -> Dict[str, Any]:
    st = parquet_file.stat() if parquet_file.exists() else None
    col_hash = hashlib.sha256("\n".join(analytical_cols).encode("utf-8")).hexdigest()
    return {
        "country_code": str(country_code),
        "target_col": str(target_col),
        "threshold": float(threshold),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "stratify": bool(stratify),
        "interim_size": st.st_size if st is not None else None,
        "interim_mtime_ns": st.st_mtime_ns if st is not None else None,
        "analytical_columns_sha256": col_hash,
        "n_analytical_cols": len(analytical_cols),
    }


def prepare_train_test_data(
    interim_parquet: str = "data/interim/pisa2022.parquet",
    train_out: str = "data/processed/train.parquet",
    test_out: str = "data/processed/test.parquet",
    country_code: str = "ARG",
    target_col: str = "PV1MATH",
    threshold: float = 420.07,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify: bool = True,
    force: bool = False,
    metadata_explorer: Optional[PISAMetadataExplorer] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filters PISA dataset for specified country, constructs binary target,
    projects strictly analytical columns (removing leakage/target columns),
    and performs an atomically persisted stratified train/test split with
    parameter/source fingerprint caching.
    """
    train_path = Path(train_out)
    test_path = Path(test_out)
    meta_path = train_path.with_suffix(train_path.suffix + ".meta.json")
    parquet_file = Path(interim_parquet)

    if not parquet_file.exists():
        if not force and train_path.exists() and test_path.exists() and meta_path.exists():
            logger.info(f"Loading cached train/test splits from {train_path.parent} (interim parquet absent)...")
            return pd.read_parquet(train_path), pd.read_parquet(test_path)
        raise FileNotFoundError(f"Interim parquet file not found at: {parquet_file}")

    # Resolve metadata and Parquet schema BEFORE reading any rows so non-analytical columns are never loaded
    if metadata_explorer is None:
        metadata_explorer = PISAMetadataExplorer()

    dataset = ds.dataset(str(parquet_file), format="parquet")
    all_cols = list(dataset.schema.names)
    if "CNT" not in all_cols:
        raise KeyError(f"Country column 'CNT' not found in {parquet_file}.")
    if target_col not in all_cols:
        raise KeyError(f"Target column '{target_col}' not found in dataset columns.")

    schema = metadata_explorer.get_schema_categorization(all_cols)
    analytical_set = set(
        schema["nominal_cols"]
        + schema["ordinal_discrete_cols"]
        + schema["binary_cols"]
        + schema["continuous_cols"]
    )
    analytical_cols = [c for c in all_cols if c in analytical_set]
    expected_fp = _compute_split_fingerprint(
        country_code=country_code,
        target_col=target_col,
        threshold=threshold,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
        parquet_file=parquet_file,
        analytical_cols=analytical_cols,
    )

    if not force and train_path.exists() and test_path.exists():
        if meta_path.exists():
            try:
                cached_fp = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached_fp = None
            if cached_fp == expected_fp:
                logger.info(f"Loading fingerprint-verified train/test splits from {train_path.parent}...")
                train_df = pd.read_parquet(train_path)
                test_df = pd.read_parquet(test_path)
                logger.info(f"Loaded train: {train_df.shape}, test: {test_df.shape}")
                return train_df, test_df
            logger.info("Cached train/test split fingerprint mismatch; regenerating splits...")
        else:
            logger.info("Cached train/test splits missing fingerprint sidecar; regenerating splits...")

    projected_cols = list(analytical_cols)
    if target_col not in analytical_set:
        projected_cols.append(target_col)

    dropped_non_analytical = len(all_cols) - len(analytical_cols)
    logger.info(
        f"Reading {country_code} subset from {parquet_file} "
        f"(projecting {len(projected_cols)}/{len(all_cols)} columns; skipping {dropped_non_analytical} non-analytical)..."
    )
    country_filter = ds.field("CNT") == country_code
    table = dataset.to_table(filter=country_filter, columns=projected_cols)
    df = table.to_pandas()
    if df.empty:
        raise ValueError(f"No rows found for country_code='{country_code}' in {parquet_file}.")
    logger.info(f"Filtered {country_code} data: {df.shape[0]} rows, {df.shape[1]} projected columns.")

    # Filter null and format-declared SAS missing codes on target_col prior to binarizing
    valid_mask = df[target_col].notnull()
    target_missing_codes = metadata_explorer.get_missing_codes(target_col)
    if target_missing_codes:
        valid_mask = valid_mask & ~df[target_col].isin(target_missing_codes)
    if not valid_mask.all():
        dropped = int((~valid_mask).sum())
        logger.warning(f"Dropping {dropped} rows with null or SAS missing codes in {target_col}.")
        df = df[valid_mask].copy()
    if df.empty:
        raise ValueError(f"No valid rows remain for country_code='{country_code}' after filtering {target_col}.")

    df["target"] = (df[target_col] >= threshold).astype(int)

    # Explicitly drop target_col regardless of whether it was categorized as PV or analytical
    if target_col in df.columns:
        df.drop(columns=[target_col], inplace=True)

    counts = df["target"].value_counts().to_dict()
    proportions = df["target"].value_counts(normalize=True).to_dict()
    logger.info(
        f"Target distribution (Threshold = {threshold}): "
        f"Class 0 (Low): {counts.get(0, 0)} ({proportions.get(0, 0.0)*100:.2f}%), "
        f"Class 1 (High): {counts.get(1, 0)} ({proportions.get(1, 0.0)*100:.2f}%)"
    )

    logger.info(
        f"Performing {'stratified ' if stratify else ''}split "
        f"({int((1-test_size)*100)}% train / {int(test_size*100)}% test, seed={random_state})..."
    )
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"] if stratify else None,
    )

    _atomic_write_parquet(train_df, train_path)
    _atomic_write_parquet(test_df, test_path)
    _atomic_write_json(expected_fp, meta_path)
    logger.info(f"Saved train set ({train_df.shape}) to {train_path}")
    logger.info(f"Saved test set ({test_df.shape}) to {test_path}")

    return train_df, test_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    prepare_train_test_data()
