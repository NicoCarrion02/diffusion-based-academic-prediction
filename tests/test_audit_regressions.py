"""
Targeted, fast tmp_path regression test suite covering audit fixes from Groups 1-4:
- SAS quote-aware parser & 2-endpoint ordinal classification (C02, C31, C42)
- Nominal NaN preservation, >50% missingness drop & leakage blocklist (C01, C03, C29)
- FeatureSelector variance/ordinal/anchor guards & FeatureCategorization (C23, C40)
- OOF FeatureEncoderScaler parity, sklearn clone, neutral missing-col fill (C05, C29, I07)
- Sidecar cache invalidation across loader, balancer, and Nested CV (C04, C17, C18)
- TabRep finite guards, local RNG, full-ref >500-row memorization & dynamic Q-Q (C11, C13, C14, C24, C39, C41, C44)
- TabPFN guards, manual-mode fail-fast, metrics/plots edge cases & Holm/Phipson-Smyth stats (C08, C15, C30, C38, I10)
- SHAP display_data, <2-sample waterfall guard, cached two-tier PermutationExplainer & concordance (C26, I02)
- Threshold tuning, inner_validation_protocol & isolated manual-mode MasterPipeline smoke test (C06, C20, C25, C27, C28)
"""

import builtins
import types
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from src.data.loader import prepare_train_test_data
from src.data.metadata_explorer import PISAMetadataExplorer
from src.evaluation.explainability import (
    compute_permutation_shap_explanations,
    compute_shap_explanations,
    compute_shap_rank_concordance,
    plot_shap_waterfall_cases,
)
from src.evaluation.metrics import compute_binary_metrics
from src.evaluation.plots import (
    plot_feature_importances,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from src.evaluation.statistical_tests import (
    compute_holdout_statistical_tests,
    holm_bonferroni_adjust,
)
from src.evaluation.tuning import (
    NestedFoldCacheManager,
    NestedModelTunerSelector,
    encode_balanced_with_oof_parity,
    find_optimal_threshold,
)
from src.features.cleaner import (
    FeatureCategorization,
    categorize_pisa_features,
    clean_pisa_survey_codes,
)
from src.features.encoders import FrequencyEncoder
from src.features.preprocessor import FeatureEncoderScaler, NativeImputer
from src.features.selector import FeatureSelector
from src.models.classifiers.tabpfn_classifier import (
    build_tabpfn_classifier,
    tabpfn_logits_to_probs,
    train_tabpfn,
)
from src.models.diffusion.balancer import DatasetBalancer
from src.models.diffusion.diagnostics import (
    assert_synthetic_validity,
    compute_distribution_metrics,
    plot_distribution_audit,
)
from src.models.diffusion.tabrep_adapter import (
    TabRepContinuousEncoder,
    TabRepDiffusionModel,
)


def _mini_explorer() -> PISAMetadataExplorer:
    explorer = PISAMetadataExplorer()
    explorer.dictionary = {
        "CNT": {
            "name": "CNT",
            "label": "Country",
            "variable_type": "identifier_admin",
            "storage_type": "string",
            "storage_width": 8,
            "format_name": "$CNTF",
            "categories": {},
            "missing_codes": {},
        },
        "ESCS": {
            "name": "ESCS",
            "label": "ESCS",
            "variable_type": "continuous_scale",
            "storage_type": "double",
            "storage_width": 8,
            "format_name": "ESCSF",
            "categories": {},
            "missing_codes": {"99": "Missing"},
        },
        "HOMEPOS": {
            "name": "HOMEPOS",
            "label": "HOMEPOS",
            "variable_type": "continuous_scale",
            "storage_type": "double",
            "storage_width": 8,
            "format_name": "HOMEPOSF",
            "categories": {},
            "missing_codes": {"99": "Missing"},
        },
        "MATHEFF": {
            "name": "MATHEFF",
            "label": "MATHEFF",
            "variable_type": "continuous_scale",
            "storage_type": "double",
            "storage_width": 8,
            "format_name": "MATHEFFF",
            "categories": {},
            "missing_codes": {"99": "Missing"},
        },
        "REPEAT": {
            "name": "REPEAT",
            "label": "REPEAT",
            "variable_type": "binary",
            "storage_type": "double",
            "storage_width": 8,
            "format_name": "REPEATF",
            "categories": {"0": "No", "1": "Yes"},
            "missing_codes": {"9": "Missing"},
        },
        "PROGN": {
            "name": "PROGN",
            "label": "PROGN",
            "variable_type": "nominal",
            "storage_type": "string",
            "storage_width": 8,
            "format_name": "$PROGNF",
            "categories": {"1": "P1", "2": "P2", "3": "P3"},
            "missing_codes": {"99": "Missing"},
        },
        "HIGH_MISS_NOM": {
            "name": "HIGH_MISS_NOM",
            "label": "High missing nominal",
            "variable_type": "nominal",
            "storage_type": "string",
            "storage_width": 8,
            "format_name": "$HMNF",
            "categories": {"A": "A", "B": "B"},
            "missing_codes": {},
        },
        "CONST_NOM": {
            "name": "CONST_NOM",
            "label": "Near-constant nominal",
            "variable_type": "nominal",
            "storage_type": "string",
            "storage_width": 8,
            "format_name": "$CONSTF",
            "categories": {"A": "A", "B": "B"},
            "missing_codes": {},
        },
        "GOOD_NOM": {
            "name": "GOOD_NOM",
            "label": "Informative nominal",
            "variable_type": "nominal",
            "storage_type": "string",
            "storage_width": 8,
            "format_name": "$GOODF",
            "categories": {"X": "X", "Y": "Y", "Z": "Z"},
            "missing_codes": {},
        },
        "PV1MATH": {
            "name": "PV1MATH",
            "label": "Plausible Value 1 in Mathematics",
            "variable_type": "plausible_value",
            "storage_type": "double",
            "storage_width": 8,
            "format_name": None,
            "categories": {},
            "missing_codes": {"9999": "Missing"},
        },
    }
    return explorer


# ---------------------------------------------------------------------------
# 1. SAS parser & metadata classification (C02, C31, C42)
# ---------------------------------------------------------------------------
def test_sas_quote_aware_parser_and_two_endpoint_ordinal(tmp_path, monkeypatch):
    sas_text = """
    /* Block comment with fake value statement:
       value FAKEF 1='Ignore;me';
    */
    proc format;
      value ENDPTF
        1 = 'Not at all; low'
        5 = 'Very much; high'
        9 = 'Missing';
      value BINF
        0 = 'No'
        1 = 'Yes'
        9 = 'Missing';
      value $NOMF
        'A' = 'Alpha; 1'
        'B' = 'Beta'
        'C' = 'Gamma';
    run;

    data dummy;
      format SCALE_ENDPT ENDPTF. BIN_VAR BINF. NOM_VAR $NOMF.;
    run;
    """
    sas_path = tmp_path / "synthetic.FORMAT.SAS"
    sas_path.write_text(sas_text, encoding="utf-8")

    fake_meta = types.SimpleNamespace(
        column_names=["SCALE_ENDPT", "BIN_VAR", "NOM_VAR", "CONT_UNFMT"],
        column_names_to_labels={
            "SCALE_ENDPT": "Two-endpoint ordinal scale",
            "BIN_VAR": "Binary indicator",
            "NOM_VAR": "Nominal category",
            "CONT_UNFMT": "Unformatted continuous double",
        },
        readstat_variable_types={
            "SCALE_ENDPT": "double",
            "BIN_VAR": "double",
            "NOM_VAR": "string",
            "CONT_UNFMT": "double",
        },
        variable_storage_width={
            "SCALE_ENDPT": 8,
            "BIN_VAR": 8,
            "NOM_VAR": 8,
            "CONT_UNFMT": 8,
        },
    )
    fake_sas_data = tmp_path / "synthetic.SAS7BDAT"
    fake_sas_data.write_bytes(b"mock")
    monkeypatch.setattr(
        "src.data.metadata_explorer.pyreadstat.read_sas7bdat",
        lambda path, metadataonly=True: (pd.DataFrame(), fake_meta),
    )

    cache_path = tmp_path / "nested_dir" / "meta_cache.json"
    explorer = PISAMetadataExplorer(
        sas_data_path=str(fake_sas_data),
        sas_format_path=str(sas_path),
        cache_path=str(cache_path),
    )
    meta = explorer.build_dictionary(force_reload=True)

    assert cache_path.exists()
    assert meta["SCALE_ENDPT"]["variable_type"] == "ordinal"
    assert meta["BIN_VAR"]["variable_type"] == "binary"
    assert meta["NOM_VAR"]["variable_type"] == "nominal"
    assert meta["NOM_VAR"]["categories"]["A"] == "Alpha; 1"
    assert meta["CONT_UNFMT"]["variable_type"] == "continuous_scale"


# ---------------------------------------------------------------------------
# 2. Nominal NaN preservation, >50% missingness drop & leakage blocklist (C01, C03, C29)
# ---------------------------------------------------------------------------
def test_nominal_nan_preservation_missingness_drop_and_leakage_blocklist():
    explorer = _mini_explorer()
    rng = np.random.RandomState(42)
    n = 80
    df = pd.DataFrame(
        {
            "ESCS": rng.randn(n),
            "HOMEPOS": rng.randn(n),
            "MATHEFF": rng.randn(n),
            "REPEAT": rng.choice([0.0, 1.0], n),
            "PROGN": [1.5, np.nan, "2", "99"] * (n // 4),
            "HIGH_MISS_NOM": [np.nan] * 50 + ["A"] * 15 + ["B"] * 15,
        }
    )
    y = pd.Series(rng.binomial(1, 0.35, n), name="target")

    cleaned = clean_pisa_survey_codes(df, explorer)
    # C01: nominal NaN & SAS missing code ("99") stay NaN before NativeImputer
    assert cleaned["PROGN"].isna().sum() == 40
    # C29: non-integer float 1.5 is NOT truncated to CAT_1
    assert "CAT_1.5" in set(cleaned["PROGN"].dropna().unique())
    assert cleaned["HIGH_MISS_NOM"].isna().mean() > 0.50

    # C01: FeatureSelector drops >50%-missing nominal column
    sel = FeatureSelector(max_missing_ratio=0.50, target_k=5, random_state=42)
    sel.fit(cleaned, y, metadata_explorer=explorer)
    assert "HIGH_MISS_NOM" not in sel.selected_features_

    # C03: Leakage columns (including mixed-case NatCen, PV, weights, target) are blocked
    for leak_col in ["PV2MATH", "W_FSTUWT", "SENWT", "NatCen", "target", "is_synthetic"]:
        bad_df = cleaned.copy()
        bad_df[leak_col] = 1.0
        with pytest.raises(ValueError, match="[Ll]eakage"):
            categorize_pisa_features(bad_df, explorer)


# ---------------------------------------------------------------------------
# 3. FeatureSelector variance/anchors & FeatureCategorization (C23, C40)
# ---------------------------------------------------------------------------
def test_feature_selector_guards_and_categorization():
    explorer = _mini_explorer()
    rng = np.random.RandomState(42)
    n = 100
    df = pd.DataFrame(
        {
            "ESCS": rng.randn(n),
            "HOMEPOS": rng.randn(n),
            "MATHEFF": rng.randn(n),
            "CONST_NOM": ["A"] * 99 + ["B"],
            "GOOD_NOM": rng.choice(["X", "Y", "Z"], n),
        }
    )
    y = pd.Series((df["ESCS"] > 0.4).astype(int))
    reg = FeatureCategorization(
        continuous_cols=["ESCS", "HOMEPOS", "MATHEFF"],
        ordinal_discrete_cols=[],
        nominal_cols=["CONST_NOM", "GOOD_NOM"],
    )
    assert reg["continuous_cols"] == ["ESCS", "HOMEPOS", "MATHEFF"]
    with pytest.raises(KeyError):
        _ = reg["nonexistent_bucket"]

    sel = FeatureSelector(variance_threshold=0.02, target_k=2, random_state=42)
    with pytest.raises(ValueError, match="not fitted"):
        sel.save_scores("should_fail.csv")

    sel.fit(df, y, metadata_explorer=explorer)
    assert "CONST_NOM" not in sel.selected_features_
    assert len(sel.selected_features_) <= 2


# ---------------------------------------------------------------------------
# 4. OOF FeatureEncoderScaler parity, clone, neutral missing-col fill (C05, C29, I07)
# ---------------------------------------------------------------------------
def test_oof_encoder_parity_clone_and_missing_col_fill():
    rng = np.random.RandomState(42)
    n = 120
    X = pd.DataFrame(
        {
            "ESCS": rng.randn(n) * 2.0 + 5.0,
            "HOMEPOS": rng.randn(n) - 3.0,
            "PROGN": rng.choice(["A", "B", "C"], n),
        }
    )
    y = pd.Series(rng.binomial(1, 0.3, n))
    reg = FeatureCategorization(
        continuous_cols=["ESCS", "HOMEPOS"],
        ordinal_discrete_cols=[],
        nominal_cols=["PROGN"],
    )

    # I07: sklearn.base.clone compatibility
    imp = NativeImputer()
    enc = FeatureEncoderScaler(
        scaler_type="robust",
        categorical_strategy="target_encoder",
        categorization=reg,
        random_state=42,
    )
    assert clone(imp) is not imp
    assert clone(enc) is not enc

    # C29: invalid scaler_type rejected
    with pytest.raises(ValueError, match="scaler_type"):
        FeatureEncoderScaler(scaler_type="invalid_scaler", categorization=reg).fit(X, y)

    # C05: supervised target_encoder requires y
    with pytest.raises(ValueError, match="y"):
        FeatureEncoderScaler(categorical_strategy="target_encoder", categorization=reg).fit_transform(X, None)

    # C05: OOF fit_transform preserves feature names and differs from naive transform
    X_oof = enc.fit_transform(X, y)
    X_trans = enc.transform(X)
    assert list(X_oof.columns) == ["ESCS", "HOMEPOS", "PROGN"]
    assert not np.allclose(X_oof["PROGN"].values, X_trans["PROGN"].values)

    # C05: OOF parity helper keeps real rows identical to X_oof
    X_synth = X.iloc[:10].copy()
    y_synth = pd.Series(np.ones(len(X_synth), dtype=int))
    enc_parity = FeatureEncoderScaler(
        scaler_type="robust",
        categorical_strategy="target_encoder",
        categorization=reg,
        random_state=42,
    )
    X_real_enc, y_real_clean, X_bal_enc, y_bal = encode_balanced_with_oof_parity(
        encoder=enc_parity,
        X_real_imp=X,
        y_real=y,
        X_syn_imp=X_synth,
        y_syn=y_synth,
        random_state=42,
    )
    assert len(X_real_enc) == len(X) and len(y_real_clean) == len(y)
    assert len(X_bal_enc) == len(X) + len(X_synth)
    assert len(y_bal) == len(X_bal_enc)
    # Verify synthetic rows share exact K-fold OOF support with real rows (no full-data exact-value shortcut)
    oof_support = set(np.round(X_real_enc["PROGN"].values, 8))
    syn_vals_enc = np.round(enc_parity.transform_synthetic_oof(X_synth, random_state=42)["PROGN"].values, 8)
    assert set(syn_vals_enc).issubset(oof_support)

    # C29: missing numerical column at transform fills neutral 0.0 post-scaling
    X_missing_col = X.drop(columns=["HOMEPOS"])
    X_missing_out = enc.transform(X_missing_col)
    assert np.allclose(X_missing_out["HOMEPOS"].values, 0.0)

    # C29: FrequencyEncoder resets maps_ on refit
    fe = FrequencyEncoder(cols=["C1"])
    fe.fit(pd.DataFrame({"C1": ["a", "b"]}))
    assert "C1" in fe.maps_
    fe.cols = ["C2"]
    fe.fit(pd.DataFrame({"C2": ["x", "y"]}))
    assert "C1" not in fe.maps_ and "C2" in fe.maps_


# ---------------------------------------------------------------------------
# 5. Sidecar cache invalidation (C04, C17, C18)
# ---------------------------------------------------------------------------
def test_sidecar_cache_invalidation_loader_balancer_and_nested_cv(tmp_path):
    explorer = _mini_explorer()
    rng = np.random.RandomState(42)
    n = 100
    raw_df = pd.DataFrame(
        {
            "CNT": ["ECU"] * n,
            "ESCS": rng.randn(n),
            "HOMEPOS": rng.randn(n),
            "PROGN": rng.choice(["1", "2"], n),
            "PV1MATH": [9999.0] * 10 + list(rng.uniform(350, 620, n - 10)),
        }
    )
    parquet_path = tmp_path / "raw.parquet"
    raw_df.to_parquet(parquet_path, index=False)

    train_out = tmp_path / "splits" / "train.parquet"
    test_out = tmp_path / "splits" / "test.parquet"

    # C18: filters SAS missing code 9999 from PV1MATH and drops target_col
    train_df, test_df = prepare_train_test_data(
        interim_parquet=str(parquet_path),
        train_out=str(train_out),
        test_out=str(test_out),
        country_code="ECU",
        target_col="PV1MATH",
        threshold=544.68,
        test_size=0.20,
        random_state=42,
        metadata_explorer=explorer,
    )
    assert len(train_df) + len(test_df) == 90
    assert "PV1MATH" not in train_df.columns
    assert (tmp_path / "splits" / "train.parquet.meta.json").exists()

    # C04: changing test_size invalidates cached split
    train_df_2, test_df_2 = prepare_train_test_data(
        interim_parquet=str(parquet_path),
        train_out=str(train_out),
        test_out=str(test_out),
        country_code="ECU",
        target_col="PV1MATH",
        threshold=544.68,
        test_size=0.30,
        random_state=42,
        metadata_explorer=explorer,
    )
    assert len(test_df_2) > len(test_df)

    # C18: empty DataFrame raises ValueError
    empty_pq = tmp_path / "empty.parquet"
    raw_df.iloc[:0].to_parquet(empty_pq, index=False)
    with pytest.raises(ValueError):
        prepare_train_test_data(
            interim_parquet=str(empty_pq),
            train_out=str(tmp_path / "splits_empty" / "train.parquet"),
            test_out=str(tmp_path / "splits_empty" / "test.parquet"),
            country_code="ECU",
            metadata_explorer=explorer,
        )

    # C04: DatasetBalancer sidecar invalidation on seed change
    bal_path = tmp_path / "bal.parquet"
    bal_df = pd.DataFrame(
        {
            "ESCS": rng.randn(60),
            "HOMEPOS": rng.randn(60),
            "PROGN": rng.choice(["1", "2"], 60),
            "target": [0] * 45 + [1] * 15,
        }
    )
    reg = FeatureCategorization(
        continuous_cols=["ESCS", "HOMEPOS"],
        ordinal_discrete_cols=[],
        nominal_cols=["PROGN"],
    )
    out1 = DatasetBalancer(strategy="smote_nc", k_neighbors=3, random_state=42).balance_training_data(
        bal_df, output_path=str(bal_path), categorization=reg, save_diagnostics=False
    )
    assert (tmp_path / "bal.parquet.meta.json").exists()
    out2 = DatasetBalancer(strategy="smote_nc", k_neighbors=3, random_state=99).balance_training_data(
        bal_df, output_path=str(bal_path), categorization=reg, save_diagnostics=False
    )
    assert not out1["ESCS"].equals(out2["ESCS"])

    # C04: NestedFoldCacheManager fingerprint sensitivity
    cm = NestedFoldCacheManager(cache_dir=str(tmp_path / "cv_cache"))
    X_dummy = bal_df[["ESCS", "HOMEPOS", "PROGN"]]
    fp1 = cm._fingerprint(
        X_dummy, bal_df["target"], split_id="s1", need_balanced=True,
        train_idx=np.arange(40), val_idx=np.arange(40, 60), split_seed=42,
    )
    fp2 = cm._fingerprint(
        X_dummy, bal_df["target"], split_id="s1", need_balanced=True,
        train_idx=np.arange(1, 41), val_idx=np.arange(40, 60), split_seed=42,
    )
    fp3 = cm._fingerprint(
        X_dummy, bal_df["target"], split_id="s1", need_balanced=True,
        train_idx=np.arange(40), val_idx=np.arange(40, 60), split_seed=99,
    )
    assert fp1 != fp2 and fp1 != fp3


# ---------------------------------------------------------------------------
# 6. TabRep guards, local RNG, enable_gpu & n_1 == 0 (C13, C24, C41)
# ---------------------------------------------------------------------------
def test_tabrep_guards_and_local_rng():
    rng = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "ESCS": rng.randn(40),
            "HOMEPOS": rng.randn(40),
            "PROGN": ["A", "B", None, "A"] * 10,
        }
    )
    reg = FeatureCategorization(
        continuous_cols=["ESCS", "HOMEPOS"],
        ordinal_discrete_cols=[],
        nominal_cols=["PROGN"],
    )

    # C13: NaN / Inf numerical inputs rejected
    df_nan = df.copy()
    df_nan.loc[0, "ESCS"] = np.nan
    with pytest.raises(ValueError, match="non-finite|NaN"):
        TabRepContinuousEncoder(random_state=42).fit(df_nan, categorization=reg)

    df_inf = df.copy()
    df_inf.loc[0, "ESCS"] = np.inf
    with pytest.raises(ValueError, match="non-finite|Inf"):
        TabRepContinuousEncoder(random_state=42).fit(df_inf, categorization=reg)

    # C24: "MISSING" included in nominal vocab when nulls exist
    enc = TabRepContinuousEncoder(random_state=42).fit(df, categorization=reg)
    assert "MISSING" in enc.cat_mappings["PROGN"]

    # C41: TabRepDiffusionModel.sample uses local torch.Generator without mutating global RNG
    model = TabRepDiffusionModel(
        num_timesteps=4, hidden_dims=[16, 16], dim_t=16, device="cpu", random_state=42
    )
    model.fit(df, categorization=reg, epochs=3, batch_size=16)
    torch.manual_seed(1234)
    before_state = torch.get_rng_state()
    s1 = model.sample(num_samples=10, seed=7)
    after_state = torch.get_rng_state()
    s2 = model.sample(num_samples=10, seed=7)
    assert torch.equal(before_state, after_state)
    pd.testing.assert_frame_equal(s1, s2)

    # C24: n_1 == 0 raises ValueError & enable_gpu=False respected & device="auto" resolves cleanly
    auto_model = TabRepDiffusionModel(
        num_timesteps=4, hidden_dims=[16, 16], dim_t=16, device="auto", random_state=42
    )
    assert auto_model.device.type in {"cpu", "cuda"}
    bal_zero = df.copy()
    bal_zero["target"] = 0
    balancer = DatasetBalancer(strategy="tabrep", enable_gpu=False, random_state=42)
    assert balancer.enable_gpu is False
    with pytest.raises(ValueError, match="minority"):
        balancer.balance_training_data(bal_zero, categorization=reg, save_diagnostics=False)


# ---------------------------------------------------------------------------
# 7. Diagnostics full-ref >500-row memorization, empty/all-NaN & dynamic Q-Q (C11, C14, C24, C39, C44)
# ---------------------------------------------------------------------------
def test_diagnostics_full_ref_memorization_empty_and_dynamic_qq(tmp_path):
    rng = np.random.RandomState(42)
    n_real = 600
    real_df = pd.DataFrame(
        {
            "F1": rng.randn(n_real),
            "F2": rng.randn(n_real) * 2.0,
            "ALL_NAN": np.nan,
            "CAT": rng.choice(["X", "Y", "Z"], n_real),
        }
    )
    synth_df = pd.DataFrame(
        {
            "F1": rng.randn(20) + 10.0,
            "F2": rng.randn(20) + 10.0,
            "ALL_NAN": np.nan,
            "CAT": rng.choice(["X", "Y", "Z"], 20),
        }
    )
    # Place exact copy of row 599 (beyond old 500-row cap) into synth_df
    synth_df.iloc[0] = real_df.iloc[599]

    # C14 + C44: full-reference memorization finds row 599 & all-NaN column does not crash
    feat_df, summary = compute_distribution_metrics(
        real_df, synth_df, feature_names=["F1", "F2", "ALL_NAN", "CAT"]
    )
    assert summary["exact_copy_rate_pct"] >= (1.0 / len(synth_df)) * 100.0 - 1e-6
    assert pd.isna(feat_df.loc[feat_df["feature"] == "ALL_NAN", "ks_stat"].iloc[0])

    # C39: precomputed_summary accepted by assert_synthetic_validity on clean frames
    clean_real = real_df.drop(columns=["ALL_NAN"])
    clean_synth = synth_df.drop(columns=["ALL_NAN"])
    assert_synthetic_validity(
        clean_real, clean_synth, max_mean_oob=100.0, max_mean_ks=1.0, precomputed_summary=summary
    )

    # C11 + C24: plot_distribution_audit succeeds without "ESCS" column
    fig_path = tmp_path / "diag_no_escs.png"
    plot_distribution_audit(
        real_df=clean_real,
        synth_df=clean_synth,
        feature_metrics_df=feat_df[feat_df["feature"] != "ALL_NAN"],
        output_path=str(fig_path),
        key_features=["F1", "F2"],
    )
    assert fig_path.exists()

    # C44: empty feature list still returns typed schema DataFrame
    empty_metrics, _ = compute_distribution_metrics(real_df, synth_df, feature_names=[])
    assert "feature" in empty_metrics.columns and empty_metrics.empty


# ---------------------------------------------------------------------------
# 8. TabPFN guards & manual-mode fail-fast (C15, C21, C38, I10)
# ---------------------------------------------------------------------------
def test_tabpfn_guards_and_manual_mode_fail_fast(monkeypatch):
    # C15: empty training array raises ValueError outside try block
    with pytest.raises(ValueError):
        train_tabpfn(np.empty((0, 3)), np.empty((0,)), np.zeros((2, 3)))

    # C15: logit fallback warns on n_estimators > shape[0] & raises on balance_probabilities=True
    class _FakeTabPFN:
        pass

    raw_logits = np.zeros((2, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="balance_probabilities"):
        tabpfn_logits_to_probs(
            _FakeTabPFN(), raw_logits, n_estimators=2, balance_probabilities=True
        )

    probs = tabpfn_logits_to_probs(_FakeTabPFN(), raw_logits, n_estimators=5)
    assert probs.shape == (4,)

    # C38: build_tabpfn_classifier returns None on ImportError
    real_import = builtins.__import__

    def _block_tabpfn(name, *args, **kwargs):
        if name == "tabpfn" or name.startswith("tabpfn."):
            raise ImportError("mocked missing tabpfn")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tabpfn)
    assert build_tabpfn_classifier() is None
    monkeypatch.setattr(builtins, "__import__", real_import)

    # I10: manual mode explicitly requesting tabpfn without auth/cache raises RuntimeError
    monkeypatch.setattr("src.evaluation.tuning.is_tabpfn_available", lambda require_token=True: False)
    with pytest.raises(RuntimeError, match="[Tt]abPFN"):
        NestedModelTunerSelector(
            mode="manual",
            selected_models=["tabpfn"],
            regime="unbalanced",
        )


# ---------------------------------------------------------------------------
# 9. Metrics, plots edge cases & Holm / Phipson-Smyth stats (C08, C30, C43)
# ---------------------------------------------------------------------------
def test_metrics_plots_and_holm_phipson_smyth_stats(tmp_path):
    # C30: single-class y_true -> NaN ROC-AUC without crashing
    m_single = compute_binary_metrics(np.zeros(10, dtype=int), np.zeros(10, dtype=int), np.full(10, 0.1))
    assert np.isnan(m_single["roc_auc"])
    assert m_single["f1_high_performing"] == 0.0

    # C30: empty-dict / empty-Series plot guards
    with pytest.raises(ValueError):
        plot_roc_curves({}, str(tmp_path / "empty_roc.png"))
    with pytest.raises(ValueError):
        plot_precision_recall_curves({}, str(tmp_path / "empty_pr.png"))
    with pytest.raises(ValueError):
        plot_feature_importances(pd.Series(dtype=float), str(tmp_path / "empty_fi.png"))

    # C08: Holm-Bonferroni monotonicity + 8-row holdout schema + Phipson-Smyth floor
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert len(adj) == 4
    assert np.all((adj >= 0.0) & (adj <= 1.0))
    assert adj[0] <= adj[2] <= adj[1] <= adj[3]

    rng = np.random.RandomState(42)
    y_true = rng.binomial(1, 0.3, 120)
    p_a = np.clip(y_true * 0.6 + rng.uniform(0, 0.35, 120), 0.01, 0.99)
    p_b = np.clip(y_true * 0.75 + rng.uniform(0, 0.25, 120), 0.01, 0.99)
    n_boot = 99
    stats_df = compute_holdout_statistical_tests(
        y_true=y_true,
        probs_unbal=p_a,
        preds_unbal=(p_a >= 0.5).astype(int),
        probs_bal=p_b,
        preds_bal=(p_b >= 0.5).astype(int),
        model_name="TestModel",
        n_bootstrap=n_boot,
        random_state=42,
    )
    assert len(stats_df) == 8
    brier_mask = stats_df["metric"].isin(["Brier Score", "Brier Score (Class 1)"])
    assert stats_df.loc[brier_mask, "wilcoxon_pvalue"].notna().all()
    assert stats_df.loc[~brier_mask, "wilcoxon_pvalue"].isna().all()
    assert (stats_df["bootstrap_p_two_sided"] >= 1.0 / (n_boot + 1) - 1e-12).all()
    assert "bootstrap_p_holm" in stats_df.columns


# ---------------------------------------------------------------------------
# 10. SHAP display_data, <2-sample waterfall guard & cached TabPFN PermutationExplainer (C26, I02)
# ---------------------------------------------------------------------------
def test_shap_display_data_waterfall_guard_and_tabpfn_permutation_cache(tmp_path):
    rng = np.random.RandomState(42)
    X_enc = pd.DataFrame(rng.randn(50, 4), columns=["F1", "F2", "F3", "F4"])
    X_native = X_enc * 10.0 + 100.0
    y = pd.Series([0] * 40 + [1] * 10)

    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42).fit(X_enc, y)
    # C26: display_data attached cleanly to Explanation.display_data
    _, sv = compute_shap_explanations(rf, X_enc, display_data=X_native)
    assert np.allclose(sv.display_data, X_native.values)

    # C26: <2 minority samples in waterfall does not raise IndexError
    y_one_pos = np.array([0] * 49 + [1])
    probs = rf.predict_proba(X_enc)[:, 1]
    plot_shap_waterfall_cases(sv, y_one_pos, probs, output_dir=str(tmp_path / "wf"))
    assert len(list((tmp_path / "wf").glob("*.png"))) >= 3

    # I02: cached two-tier PermutationExplainer + rank concordance
    call_counter = {"n": 0}

    class _FastMockModel:
        def predict_proba(self, X):
            call_counter["n"] += 1
            arr = np.asarray(X, dtype=np.float32)
            p1 = 1.0 / (1.0 + np.exp(-arr[:, 0]))
            return np.column_stack([1.0 - p1, p1])

    cache_file = tmp_path / "tabpfn_shap_cache.npz"
    res1 = compute_permutation_shap_explanations(
        model=_FastMockModel(),
        X_background=X_enc,
        X_eval=X_enc,
        y_eval=y.values,
        y_pred_prob=probs,
        display_data=X_native,
        eval_samples=12,
        background_samples=8,
        max_evals=25,
        waterfall_max_evals=25,
        cache_path=str(cache_file),
        random_state=42,
    )
    assert cache_file.exists()
    first_calls = call_counter["n"]
    assert first_calls > 0

    res2 = compute_permutation_shap_explanations(
        model=_FastMockModel(),
        X_background=X_enc,
        X_eval=X_enc,
        y_eval=y.values,
        y_pred_prob=probs,
        display_data=X_native,
        eval_samples=12,
        background_samples=8,
        max_evals=25,
        waterfall_max_evals=25,
        cache_path=str(cache_file),
        random_state=42,
    )
    assert call_counter["n"] == first_calls  # strictly served from .npz cache
    assert res2["global_explanation"].values.shape == res1["global_explanation"].values.shape

    conc_df, conc_summary = compute_shap_rank_concordance(
        sv, res2["global_explanation"], model_a_name="RF", model_b_name="TabPFN", top_k_values=(3,)
    )
    assert not conc_df.empty
    assert "spearman_rho" in conc_summary


# ---------------------------------------------------------------------------
# 11. Threshold tuning & isolated manual-mode MasterPipeline smoke test (C06, C20, C25, C27, C28)
# ---------------------------------------------------------------------------
def test_threshold_tuning_and_isolated_manual_pipeline_smoke(tmp_path):
    # C25: find_optimal_threshold improves F1 on shifted probabilities
    y_true = np.array([0] * 70 + [1] * 30)
    y_prob = np.concatenate([np.full(70, 0.15), np.full(30, 0.35)])
    best_t, best_f1 = find_optimal_threshold(y_true, y_prob)
    assert 0.15 < best_t <= 0.35
    assert best_f1 == pytest.approx(1.0)

    # C20 + C25 + C28: isolated MasterPipeline manual-mode smoke test in tmp_path
    import yaml
    from src.pipeline import MasterPipeline

    rng = np.random.RandomState(42)
    n = 120
    raw_df = pd.DataFrame(
        {
            "CNT": ["ECU"] * n,
            "ESCS": rng.randn(n),
            "HOMEPOS": rng.randn(n),
            "MATHEFF": rng.randn(n),
            "REPEAT": rng.choice([0.0, 1.0], n),
            "PROGN": rng.choice(["1", "2", "3"], n),
            "PV1MATH": np.where(rng.rand(n) < 0.30, 580.0, 420.0),
        }
    )
    raw_pq = tmp_path / "data" / "interim" / "pisa_2022_ecuador.parquet"
    raw_pq.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_parquet(raw_pq, index=False)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "data": {
                    "raw_dir": str(tmp_path / "data" / "raw"),
                    "sas_filename": "dummy.SAS7BDAT",
                    "sas_format_filename": "dummy.FORMAT.SAS",
                    "interim_dir": str(tmp_path / "data" / "interim"),
                    "interim_parquet": str(raw_pq),
                    "metadata_dict_path": str(tmp_path / "data" / "interim" / "meta.json"),
                    "processed_dir": str(tmp_path / "data" / "processed"),
                    "train_parquet": str(tmp_path / "data" / "processed" / "train.parquet"),
                    "test_parquet": str(tmp_path / "data" / "processed" / "test.parquet"),
                    "train_balanced_parquet": str(tmp_path / "data" / "processed" / "train_bal.parquet"),
                    "train_balanced_smote_parquet": str(tmp_path / "data" / "processed" / "train_smote.parquet"),
                    "train_balanced_ctgan_parquet": str(tmp_path / "data" / "processed" / "train_ctgan.parquet"),
                    "cv_cache_dir": str(tmp_path / "data" / "processed" / "cv_cache"),
                },
                "scope": {
                    "country_code": "ECU",
                    "target_column": "PV1MATH",
                    "threshold": 544.68,
                },
                "split": {"test_size": 0.25, "random_state": 42, "stratify": True},
                "outputs": {
                    "figures_dir": str(tmp_path / "outputs" / "figures"),
                    "tables_dir": str(tmp_path / "outputs" / "tables"),
                },
                "execution": {"seed": 42, "use_gpu": False},
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "features.yaml").write_text(
        yaml.safe_dump(
            {
                "selection": {
                    "max_missing_ratio": 0.50,
                    "variance_threshold": 0.01,
                    "target_k": 5,
                    "method": "hybrid_importance",
                },
                "encoding": {"categorical_strategy": "target_encoder", "target_encoder_smoothing": 10.0},
                "preprocessing": {
                    "clean_survey_codes": True,
                    "numerical_imputer": "median",
                    "nominal_missing_token": "MISSING",
                    "scaler": "robust",
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "classifiers": {
                    "random_forest": {
                        "n_estimators": 150,
                        "max_depth": 8,
                        "min_samples_split": 2,
                        "min_samples_leaf": 1,
                        "max_features": "sqrt",
                        "class_weight": None,
                        "n_jobs": 1,
                    }
                },
                "diffusion": {
                    "num_timesteps": 4,
                    "hidden_dims": [16, 16],
                    "dim_t": 16,
                    "epochs": 2,
                    "batch_size": 16,
                    "enable_gpu": False,
                },
                "balancing": {
                    "strategy": "smote_nc",
                    "k_neighbors": 3,
                    "enable_gpu": False,
                    "baselines": [],
                },
                "tuning": {
                    "enabled": True,
                    "outer_cv_folds": 2,
                    "inner_cv_folds": 2,
                    "n_trials": {"random_forest": 1},
                    "primary_metric": "f1_high_performing",
                    "n_jobs": 1,
                },
                "explainability": {"tabpfn_shap": {"enabled": False}},
            }
        ),
        encoding="utf-8",
    )

    pipe = MasterPipeline(
        config_path=str(cfg_dir / "config.yaml"),
        features_path=str(cfg_dir / "features.yaml"),
        models_path=str(cfg_dir / "models.yaml"),
    )
    pipe.explorer = _mini_explorer()
    pipe.run_prepare(force=True)
    pipe.run_benchmark(
        mode="manual",
        selected_models=["random_forest"],
        regime="unbalanced",
        no_tune=True,
        force=True,
    )

    # C20: manual mode writes strictly under outputs/tables/manual/, leaving canonical dir clean
    assert not (tmp_path / "outputs" / "tables" / "benchmark_results.csv").exists()
    manual_csvs = list((tmp_path / "outputs" / "tables" / "manual").glob("benchmark_results*.csv"))
    assert len(manual_csvs) == 1
    bench_df = pd.read_csv(manual_csvs[0])
    assert {"optimal_threshold", "f1_high_performing_tuned_thresh", "recall_high_performing_tuned_thresh"}.issubset(
        bench_df.columns
    )
