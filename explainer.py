"""
explainer.py  (backend service)
================================
FastAPI-friendly wrapper around ml.src.evaluation.explainability.ModelExplainer.

Provides a single public function:

    get_explanation(url, model, X_scaled_1d, feature_names) -> dict

which returns:
    top_features     : list[{feature_name, shap_value, direction, feature_value}]
    explanation_plot : base64-encoded PNG waterfall chart (empty string on failure)

Design
------
- ModelExplainer is instantiated once per feature-name list (lru_cache).
- Background training data is loaded once from
  data/features/X_train_scaled.csv and cached.
- All errors are caught and logged; the caller always receives a valid dict
  so a failed explanation never breaks the scan endpoint.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Project root: 3 levels above this file  (backend/app/services/ → project root)
_ROOT = Path(__file__).resolve().parents[3]
_FEATURES_DIR = _ROOT / "data" / "features"


# ─────────────────────────────────────────────────────────────────────────────
# Cached helpers
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_background_data() -> np.ndarray | None:
    """
    Load X_train_scaled.csv once and cache it.
    Returns None if the file is absent (graceful degradation for tree models).
    """
    path = _FEATURES_DIR / "X_train_scaled.csv"
    if not path.exists():
        log.warning("[explainer] Background data not found at %s — "
                    "KernelExplainer will use zero background.", path)
        return None
    try:
        import pandas as pd
        df = pd.read_csv(path)
        log.info("[explainer] Background data loaded: %d rows × %d cols", *df.shape)
        return df.values.astype(float)
    except Exception as exc:
        log.warning("[explainer] Failed to load background data: %s", exc)
        return None


@lru_cache(maxsize=4)
def _get_explainer(feature_names_key: tuple[str, ...]):
    """
    Return a ModelExplainer instance keyed by feature names tuple.
    Cached so the same instance is reused across requests.
    """
    try:
        import sys
        sys.path.insert(0, str(_ROOT))
        from ml.src.evaluation.explainability import ModelExplainer
        return ModelExplainer(
            feature_names = list(feature_names_key),
            results_dir   = _ROOT / "results",
        )
    except ImportError as exc:
        log.error("[explainer] Cannot import ModelExplainer: %s", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_explanation(
    url: str,
    model: Any,
    X_scaled_1d: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
) -> dict:
    """
    Generate SHAP explanation for a single prediction.

    Parameters
    ----------
    url           : The scanned URL (used in plot annotation only).
    model         : Fitted sklearn model with predict_proba.
    X_scaled_1d   : 1-D numpy array of scaled features, length == len(feature_names).
    feature_names : Ordered list of feature names the model was trained on.
    top_n         : Number of top features to return.

    Returns
    -------
    dict
        top_features     : list[{feature_name, shap_value, direction, feature_value}]
                           Sorted by descending |shap_value|.
        explanation_plot : str  — base64 PNG waterfall chart, or "" on failure.
    """
    _empty = {"top_features": [], "explanation_plot": ""}

    if not feature_names:
        return _empty

    explainer = _get_explainer(tuple(feature_names))
    if explainer is None:
        return _empty

    background = _load_background_data()
    # Slice background to match the feature count this model expects
    n = len(feature_names)
    if background is not None and background.shape[1] != n:
        background = background[:, :n] if background.shape[1] > n else None

    try:
        result = explainer.explain_single(
            url            = url,
            model          = model,
            feature_values = X_scaled_1d[:n],
            background_data= background,
            top_n          = top_n,
        )
        return {
            "top_features":     result.get("top_features", []),
            "explanation_plot": result.get("waterfall_plot_b64", ""),
        }
    except Exception as exc:
        log.warning("[explainer] explain_single failed for %s: %s", url, exc)
        return _empty


def clear_cache() -> None:
    """Invalidate all cached explainer instances and background data."""
    _load_background_data.cache_clear()
    _get_explainer.cache_clear()
    log.info("[explainer] Cache cleared.")
