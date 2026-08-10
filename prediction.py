"""
prediction.py
=============
Real ML inference service for the phishing-detector backend.

Loads the best active model (joblib) and the fitted scaler from disk,
extracts 39 URL features via URLFeatureExtractor, scales them, and
returns a structured prediction dict compatible with ScanResponse.

Model search order
------------------
1. Reads ``saved_models/<ModelName>.joblib`` for the model flagged
   ``is_active=True`` in the MySQL ``model_registry`` table (requires DB).
2. Falls back to ``saved_models/RandomForest.joblib`` if DB is unavailable.
3. Falls back to a deterministic placeholder if no model file is found.

SHAP explanations
-----------------
If the loaded model supports ``predict_proba`` AND the ``shap`` package is
installed, real SHAP TreeExplainer values are returned.  Otherwise a
feature-importance proxy is used (no additional dependency required).
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .feature_extractor import URLFeatureExtractor

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parents[3]          # project root
_SAVED_MODELS = _ROOT / "saved_models"
_SCALER_PATH  = _ROOT / "data" / "features" / "scaler.joblib"

# ── Singleton extractor ───────────────────────────────────────────────────────

_extractor = URLFeatureExtractor()
_feature_names: list[str] = _extractor.get_feature_names()


# ── Model loading ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_scaler():
    if _SCALER_PATH.exists():
        scaler = joblib.load(_SCALER_PATH)
        log.info("[prediction] Scaler loaded from %s", _SCALER_PATH)
        return scaler
    log.warning("[prediction] Scaler not found at %s — using raw features", _SCALER_PATH)
    return None


def _active_model_name_from_db() -> str | None:
    """Query MySQL for the is_active model name. Returns None on any error."""
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        return None
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(db_url.replace("mysql+aiomysql", "mysql+pymysql"))
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT model_name FROM model_registry WHERE is_active = 1 LIMIT 1")
            ).fetchone()
        return row[0] if row else None
    except Exception as exc:
        log.debug("[prediction] DB lookup failed: %s", exc)
        return None


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, str]:
    """Return (model, model_name). Result is cached after first call."""
    # 1. Try active model from DB
    name = _active_model_name_from_db()
    if name:
        path = _SAVED_MODELS / f"{name}.joblib"
        if path.exists():
            model = joblib.load(path)
            log.info("[prediction] Loaded active model '%s' from %s", name, path)
            return model, name

    # 2. Prefer RandomForest as default
    for candidate in ["RandomForest", "XGBoost", "LightGBM", "SVM",
                       "LogisticRegression", "DecisionTree", "KNN", "NaiveBayes"]:
        path = _SAVED_MODELS / f"{candidate}.joblib"
        if path.exists():
            model = joblib.load(path)
            log.info("[prediction] Loaded fallback model '%s' from %s", candidate, path)
            return model, candidate

    log.warning("[prediction] No trained model found — using placeholder")
    return None, "placeholder_v0"


# ── SHAP / feature importance proxy ──────────────────────────────────────────

def _build_shap_explanation(model, X_scaled: np.ndarray, feature_names: list[str]) -> list[dict]:
    """
    Try real SHAP TreeExplainer; fall back to feature-importance proxy.
    Returns list[{feature, value, shap_value}].
    """
    raw_values = X_scaled[0].tolist()

    try:
        import shap  # type: ignore
        if hasattr(model, "predict_proba"):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_scaled)
            # shap_values may be list[ndarray] (one per class) or ndarray
            if isinstance(shap_vals, list):
                sv = shap_vals[1][0]   # class-1 (phishing) SHAP values
            else:
                sv = shap_vals[0]
            return [
                {"feature": fn, "value": round(rv, 6), "shap_value": round(float(sv[i]), 6)}
                for i, (fn, rv) in enumerate(zip(feature_names, raw_values))
            ]
    except Exception:
        pass

    # Proxy: use feature_importances_ if available, else use |scaled_value|
    importances: np.ndarray | None = getattr(model, "feature_importances_", None)
    if importances is not None:
        proxy = importances
    else:
        proxy = np.abs(X_scaled[0])

    total = proxy.sum() or 1.0
    return [
        {
            "feature": fn,
            "value": round(rv, 6),
            "shap_value": round(float(proxy[i] / total), 6),
        }
        for i, (fn, rv) in enumerate(zip(feature_names, raw_values))
    ]


# ── Main predict() ────────────────────────────────────────────────────────────

def predict(url: str) -> dict:
    """
    Extract features → scale → infer → return structured result.

    Returns
    -------
    dict with keys: prediction, confidence, risk_level, features,
                    shap_explanation, model_used
    """
    # 1. Feature extraction
    raw_features: dict = _extractor.extract(url)
    features_series = pd.Series(raw_features)

    # Reindex to match training feature order (fills missing with 0)
    X_raw = features_series.reindex(_feature_names, fill_value=0).values.reshape(1, -1)

    # 2. Determine the 38 features the scaler/model were trained on
    scaler = _load_scaler()
    model, model_name = _load_model()

    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        model_cols: list[str] = list(scaler.feature_names_in_)
    else:
        # Fallback: drop binary flag columns absent from scaler
        model_cols = [f for f in _feature_names if f != "extraction_failed"]

    # Build the 38-column input array (same order the model expects)
    model_col_idx = [_feature_names.index(c) for c in model_cols if c in _feature_names]
    X_model = X_raw[:, model_col_idx]   # shape (1, 38)

    # Scale if scaler available
    X_input = scaler.transform(X_model) if scaler is not None else X_model

    # 3. Inference

    if model is None:
        # Placeholder fallback
        import hashlib, random
        seed = int(hashlib.md5(url.encode()).hexdigest(), 16) % (2 ** 32)
        rng = random.Random(seed)
        confidence = round(rng.uniform(0.55, 0.99), 4)
        prediction = rng.choice(["phishing", "legitimate"])
        risk_level = (
            "high" if prediction == "phishing" and confidence >= 0.80
            else "medium" if prediction == "phishing"
            else "low"
        )
        return {
            "prediction": prediction,
            "confidence": confidence,
            "risk_level": risk_level,
            "features": raw_features,
            "shap_explanation": [],
            "model_used": model_name,
        }

    # 4. Predict
    label: int = int(model.predict(X_input)[0])
    prediction = "phishing" if label == 1 else "legitimate"

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_input)[0]
        confidence = round(float(proba[label]), 4)
    else:
        # Decision function → sigmoid-like normalisation
        if hasattr(model, "decision_function"):
            df_val = model.decision_function(X_input)[0]
            confidence = round(float(1 / (1 + np.exp(-abs(df_val)))), 4)
        else:
            confidence = 1.0 if label == 1 else 0.0

    risk_level = (
        "high"   if prediction == "phishing" and confidence >= 0.80
        else "medium" if prediction == "phishing"
        else "low"
    )

    # 5. SHAP / explanations (legacy list for backward compat)
    shap_explanation = _build_shap_explanation(model, X_input, model_cols)

    # 6. Rich explainability: waterfall plot + top-10 SHAP features
    top_features: list[dict] = []
    explanation_plot: str = ""
    try:
        from app.services.explainer import get_explanation
        exp_result      = get_explanation(url, model, X_input[0], model_cols)
        top_features     = exp_result.get("top_features", [])
        explanation_plot = exp_result.get("explanation_plot", "")
    except Exception as _exc:
        log.debug("[prediction] Rich explanation skipped: %s", _exc)

    return {
        "prediction":       prediction,
        "confidence":       confidence,
        "risk_level":       risk_level,
        "features":         raw_features,
        "shap_explanation": shap_explanation,
        "model_used":       model_name,
        "top_features":     top_features,
        "explanation_plot": explanation_plot,
    }


# ── Cache invalidation helper (call after activating a new model) ─────────────

def reload_model() -> None:
    """Clear the model cache so the next predict() call loads fresh."""
    _load_model.cache_clear()
    _load_scaler.cache_clear()
    log.info("[prediction] Model and scaler cache cleared — will reload on next call")
