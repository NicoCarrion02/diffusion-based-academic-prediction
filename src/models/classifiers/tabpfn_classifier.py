"""
TabPFNv3 classifier wrapper for tabular academic prediction.
Utilizes PriorLabs' prior-fitted in-context learning foundation model for tabular data,
including single-pass raw-logit extraction for computationally tractable inference calibration.
"""

import inspect
import logging
import os
import random
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, Union
import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

PLACEHOLDER_TOKENS = {
    "",
    "your_tabpfn_api_key_here",
    "your_hf_token_here",
    "your_api_key_here",
}


def _bridge_tabpfn_hf_token() -> bool:
    """Bridge a Hugging Face TABPFN_TOKEN (hf_*) to HF_TOKEN only if HF_TOKEN is unset."""
    hf_val = os.environ.get("HF_TOKEN", "").strip()
    tp_val = os.environ.get("TABPFN_TOKEN", "").strip()
    if (not hf_val or hf_val in PLACEHOLDER_TOKENS) and tp_val and tp_val not in PLACEHOLDER_TOKENS and tp_val.startswith("hf_"):
        os.environ["HF_TOKEN"] = tp_val
        return True
    return False


def ensure_env_loaded(dotenv_path: Optional[Union[str, Path]] = None) -> bool:
    """Explicitly load .env without overriding shell env vars, then bridge hf_* tokens."""
    loaded = False
    try:
        from dotenv import load_dotenv

        loaded = bool(load_dotenv(dotenv_path=dotenv_path, override=False))
    except ImportError:
        pass
    _bridge_tabpfn_hf_token()
    return loaded


def has_tabpfn_auth_token() -> bool:
    """Check whether TABPFN_TOKEN or HF_TOKEN is configured in the environment."""
    for env_key in ("TABPFN_TOKEN", "HF_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val and val not in PLACEHOLDER_TOKENS:
            return True
    return False


def has_cached_tabpfn_weights() -> bool:
    """Check whether TabPFN model weights are already cached locally for offline inference."""
    weight_exts = (".ckpt", ".safetensors")

    direct_dirs = []
    if os.environ.get("TABPFN_MODEL_CACHE_DIR"):
        direct_dirs.append(Path(os.environ["TABPFN_MODEL_CACHE_DIR"]))
    direct_dirs.append(Path.home() / ".cache" / "tabpfn")
    if os.environ.get("LOCALAPPDATA"):
        direct_dirs.append(Path(os.environ["LOCALAPPDATA"]) / "tabpfn")

    for d in direct_dirs:
        if d.is_dir():
            for ext in weight_exts:
                if any(p.is_file() and p.stat().st_size > 0 for p in d.rglob(f"*{ext}")):
                    return True

    hf_hub_dirs = []
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        hf_hub_dirs.append(Path(os.environ["HUGGINGFACE_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hf_hub_dirs.append(Path(os.environ["HF_HOME"]) / "hub")
    hf_hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    for hub in hf_hub_dirs:
        if hub.is_dir():
            for repo_dir in hub.iterdir():
                name_low = repo_dir.name.lower()
                if repo_dir.is_dir() and ("tabpfn" in name_low or "prior-labs" in name_low):
                    for ext in weight_exts:
                        if any(p.is_file() and p.stat().st_size > 0 for p in repo_dir.rglob(f"*{ext}")):
                            return True
    return False


def is_tabpfn_available(require_token: bool = True) -> bool:
    """Verify whether tabpfn is installed and (optionally) authenticated or locally cached."""
    try:
        import tabpfn  # noqa: F401
    except ImportError:
        return False
    if not require_token:
        return True
    return has_tabpfn_auth_token() or has_cached_tabpfn_weights()


def resolve_tabpfn_device(device: Optional[str] = None) -> str:
    """Resolve 'auto' / None device safely across GPU and CPU workstations."""
    if device is None or str(device).lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).lower().startswith("cuda") and not torch.cuda.is_available():
        logger.warning("TabPFN configured with CUDA, but CUDA is unavailable. Falling back to CPU.")
        return "cpu"
    return str(device)


def build_tabpfn_classifier(
    device: Optional[str] = "auto",
    n_estimators: int = 4,
    softmax_temperature: Any = 0.9,
    average_before_softmax: bool = False,
    balance_probabilities: bool = False,
    ignore_pretraining_limits: bool = True,
    memory_saving_mode: Any = "auto",
    random_state: int = 42,
    **kwargs,
) -> Optional[object]:
    """
    Construct a TabPFNv3 classifier validated against the installed package signature.
    Returns None if tabpfn is not installed.
    """
    try:
        from tabpfn import TabPFNClassifier
    except ImportError:
        logger.warning(
            "tabpfn package is not installed. TabPFNv3 classifier unavailable. "
            "To install, run: pip install tabpfn"
        )
        return None

    resolved_device = resolve_tabpfn_device(device)
    sig = inspect.signature(TabPFNClassifier.__init__)
    accepted = set(sig.parameters.keys()) - {"self"}

    candidate_kwargs: Dict[str, Any] = {
        "device": resolved_device,
        "n_estimators": n_estimators,
        "softmax_temperature": softmax_temperature,
        "average_before_softmax": average_before_softmax,
        "balance_probabilities": balance_probabilities,
        "ignore_pretraining_limits": ignore_pretraining_limits,
        "memory_saving_mode": memory_saving_mode,
        "random_state": random_state,
    }
    candidate_kwargs.update(kwargs)

    filtered_kwargs: Dict[str, Any] = {}
    for k, v in candidate_kwargs.items():
        if k in accepted:
            filtered_kwargs[k] = v
        else:
            logger.debug(f"Ignoring non-TabPFNClassifier parameter '{k}={v}'.")

    return TabPFNClassifier(**filtered_kwargs)


def predict_tabpfn_raw_logits(clf: Any, X: np.ndarray) -> np.ndarray:
    """
    Compute per-estimator raw logits once (shape: [n_estimators, n_samples, n_classes])
    so post-hoc inference parameters (n_estimators subsetting, softmax_temperature,
    average_before_softmax) can be tuned in milliseconds without repeating Transformer passes.
    """
    X_arr = np.asarray(X, dtype=np.float32)
    if hasattr(clf, "predict_raw_logits"):
        raw = clf.predict_raw_logits(X_arr)
        return np.asarray(raw, dtype=np.float32)

    logger.warning(
        "TabPFNv3 classifier does not expose 'predict_raw_logits'; falling back to "
        "single-estimator log(predict_proba). Ensemble-size subsetting is limited to 1 estimator."
    )
    probs = clf.predict_proba(X_arr)
    eps = 1e-7
    clipped = np.clip(probs, eps, 1.0 - eps)
    log_p = np.log(clipped)[None, :, :]
    return log_p.astype(np.float32)


def tabpfn_logits_to_probs(
    clf: Any,
    raw_logits: np.ndarray,
    n_estimators: Optional[int] = None,
    softmax_temperature: float = 0.9,
    average_before_softmax: bool = False,
    balance_probabilities: bool = False,
) -> np.ndarray:
    """
    Convert cached per-estimator raw logits into Class 1 probabilities under specified
    ensemble size, temperature scaling, and softmax aggregation order.
    """
    if n_estimators is not None and raw_logits.ndim == 3:
        if n_estimators > raw_logits.shape[0]:
            logger.warning(
                f"Requested n_estimators={n_estimators} exceeds cached raw_logits ensemble size "
                f"({raw_logits.shape[0]}); clamping to {raw_logits.shape[0]}."
            )
        logits_sub = raw_logits[:n_estimators]
    else:
        logits_sub = raw_logits

    if hasattr(clf, "logits_to_probabilities"):
        probs_t = clf.logits_to_probabilities(
            logits_sub,
            softmax_temperature=float(softmax_temperature),
            average_before_softmax=bool(average_before_softmax),
            balance_probabilities=bool(balance_probabilities),
        )
        probs_np = probs_t.detach().cpu().numpy() if isinstance(probs_t, torch.Tensor) else np.asarray(probs_t)
        return probs_np[:, 1].astype(np.float64)

    if balance_probabilities:
        raise ValueError(
            "balance_probabilities=True is not supported by the pure NumPy logits fallback "
            "(classifier does not expose 'logits_to_probabilities')."
        )

    # Pure NumPy fallback matching TabPFNv3 post-processing semantics
    scaled = logits_sub / float(softmax_temperature)
    if scaled.ndim == 3:
        if average_before_softmax:
            avg_logits = np.mean(scaled, axis=0)
            exp_l = np.exp(avg_logits - np.max(avg_logits, axis=-1, keepdims=True))
            probs_np = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        else:
            exp_l = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
            est_probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            probs_np = np.mean(est_probs, axis=0)
    else:
        exp_l = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
        probs_np = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    return probs_np[:, 1].astype(np.float64)


def _validate_tabpfn_arrays(
    X_train: Any,
    y_train: Any,
    X_test: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert TabPFNv3 input arrays outside runtime exception handlers."""
    X_tr = X_train.values.astype(np.float32) if hasattr(X_train, "values") else np.asarray(X_train, dtype=np.float32)
    y_tr = y_train.values.astype(int) if hasattr(y_train, "values") else np.asarray(y_train, dtype=int)
    X_te = X_test.values.astype(np.float32) if hasattr(X_test, "values") else np.asarray(X_test, dtype=np.float32)

    if X_tr.ndim != 2 or X_te.ndim != 2:
        raise ValueError(f"TabPFNv3 expects 2D feature matrices; got X_train={X_tr.shape}, X_test={X_te.shape}.")
    if y_tr.ndim != 1:
        raise ValueError(f"TabPFNv3 expects 1D target array; got y_train={y_tr.shape}.")
    if X_tr.shape[0] == 0 or X_te.shape[0] == 0 or X_tr.shape[1] == 0:
        raise ValueError(f"TabPFNv3 received empty input: X_train={X_tr.shape}, X_test={X_te.shape}.")
    if X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(f"Row mismatch between X_train ({X_tr.shape[0]}) and y_train ({y_tr.shape[0]}).")
    if X_tr.shape[1] != X_te.shape[1]:
        raise ValueError(
            f"Feature count mismatch between X_train ({X_tr.shape[1]}) and X_test ({X_te.shape[1]})."
        )
    if not np.isfinite(X_tr).all():
        raise ValueError("Non-finite (NaN/Inf) values detected in X_train for TabPFNv3.")
    if not np.isfinite(X_te).all():
        raise ValueError("Non-finite (NaN/Inf) values detected in X_test for TabPFNv3.")

    return X_tr, y_tr, X_te


def train_tabpfn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    device: Optional[str] = "auto",
    n_estimators: int = 4,
    softmax_temperature: Any = 0.9,
    average_before_softmax: bool = False,
    balance_probabilities: bool = False,
    ignore_pretraining_limits: bool = True,
    memory_saving_mode: Any = "auto",
    random_state: int = 42,
    max_train_samples: Optional[int] = None,
    test_chunk_size: Optional[int] = None,
    **kwargs,
) -> Tuple[Optional[object], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Fit TabPFNv3 in-context classifier on X_train and predict on X_test.
    Checks TABPFN_TOKEN and HF_TOKEN in .env / environment; skips cleanly with a warning if absent.
    """
    # Validate inputs strictly outside runtime/backend exception handlers
    X_tr, y_tr, X_te = _validate_tabpfn_arrays(X_train, y_train, X_test)
    if max_train_samples is not None and int(max_train_samples) <= 0:
        raise ValueError(f"max_train_samples must be positive, got {max_train_samples}.")
    if test_chunk_size is not None and int(test_chunk_size) <= 0:
        raise ValueError(f"test_chunk_size must be positive, got {test_chunk_size}.")

    if not is_tabpfn_available(require_token=False):
        logger.warning(
            "tabpfn package is not installed. TabPFNv3 stage will be skipped. "
            "To install, run: pip install tabpfn"
        )
        return None, None, None

    _bridge_tabpfn_hf_token()
    if not (has_tabpfn_auth_token() or has_cached_tabpfn_weights()):
        logger.warning(
            "TabPFNv3 skipped: neither TABPFN_TOKEN/HF_TOKEN nor locally cached weights were found. "
            "Continuing with Random Forest and XGBoost. To activate TabPFNv3, "
            "set TABPFN_TOKEN or HF_TOKEN in .env (see .env.example)."
        )
        return None, None, None

    if max_train_samples is not None and len(X_tr) > int(max_train_samples):
        cap = int(max_train_samples)
        logger.warning(
            f"Subsampling TabPFNv3 training set from {len(X_tr)} to max_train_samples={cap} "
            f"(stratified, random_state={random_state})."
        )
        try:
            from sklearn.model_selection import StratifiedShuffleSplit

            sss = StratifiedShuffleSplit(n_splits=1, train_size=cap, random_state=random_state)
            sub_idx, _ = next(sss.split(X_tr, y_tr))
        except ValueError:
            rng = np.random.RandomState(random_state)
            sub_idx = rng.choice(len(X_tr), size=cap, replace=False)
        X_tr = X_tr[sub_idx]
        y_tr = y_tr[sub_idx]

    if len(X_tr) > 10_000:
        logger.warning(
            f"TabPFNv3 training set has {len(X_tr)} rows (> 10,000 pretraining limit; "
            f"ignore_pretraining_limits={ignore_pretraining_limits})."
        )
    if X_tr.shape[1] > 500:
        logger.warning(
            f"TabPFNv3 input has {X_tr.shape[1]} features (> 500 pretraining limit; "
            f"ignore_pretraining_limits={ignore_pretraining_limits})."
        )

    resolved_device = resolve_tabpfn_device(device)
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger.info(
        f"Initializing TabPFNv3 (n_estimators={n_estimators}, temp={softmax_temperature}, "
        f"avg_before_softmax={average_before_softmax}) on device: {resolved_device}..."
    )
    try:
        tabpfn = build_tabpfn_classifier(
            device=resolved_device,
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            average_before_softmax=average_before_softmax,
            balance_probabilities=balance_probabilities,
            ignore_pretraining_limits=ignore_pretraining_limits,
            memory_saving_mode=memory_saving_mode,
            random_state=random_state,
            **kwargs,
        )
        if tabpfn is None:
            return None, None, None

        logger.info(f"Fitting TabPFNv3 on {len(X_tr)} samples with {X_tr.shape[1]} features...")
        tabpfn.fit(X_tr, y_tr)

        if test_chunk_size is not None and len(X_te) > int(test_chunk_size):
            chunk = int(test_chunk_size)
            prob_chunks = [
                tabpfn.predict_proba(X_te[start : start + chunk])[:, 1]
                for start in range(0, len(X_te), chunk)
            ]
            y_prob = np.concatenate(prob_chunks, axis=0)
        else:
            y_prob = tabpfn.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        logger.info("TabPFNv3 inference complete.")
        return tabpfn, y_pred, y_prob

    except torch.cuda.OutOfMemoryError:
        logger.error(
            "TabPFNv3 encountered CUDA Out-of-Memory. Reduce n_estimators or run on a server GPU with >= 16 GB VRAM."
        )
        torch.cuda.empty_cache()
        return None, None, None
    except (RuntimeError, OSError, ConnectionError, TimeoutError) as e:
        logger.error(f"TabPFNv3 runtime/backend error: {e}. Verify TABPFN_TOKEN / HF_TOKEN and cached weights.")
        return None, None, None
