"""
predictor.py
============
PhishingPredictor — the single authoritative prediction class for the
phishing-detector backend.

Design
------
- One instance is created at FastAPI *startup* (lifespan event) and stored on
  ``app.state.predictor``.  The heavy model/scaler files are loaded once into
  memory and reused for every request — no per-request disk I/O.
- ``predict(url)`` is synchronous and CPU-bound; it runs in the normal
  request thread.  FastAPI wraps it with ``run_in_executor`` only if called
  from an async route (done in ``predict_and_save``).
- ``predict_and_save(url, db)`` is the async method that routes call:
  it runs ``predict()`` in a thread pool, writes to ``scan_history``, and
  returns the completed ``ScanHistory`` ORM row + the full result dict.
- ``reload_model()`` is called by the /api/models/:id/activate endpoint to
  swap the active model without restarting the server.

Edge cases handled
------------------
- Empty / whitespace-only URL → ValueError raised before inference
- URL too long (> 2 048 chars) → clamped, flagged in features
- Model not found on disk → placeholder deterministic response
- Scaler not found → raw (unscaled) features used
- Feature extraction exception → all-zero feature vector, extraction_failed=1
- SHAP / explainability failure → empty explanation, prediction still returned
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.services.feature_extractor import URLFeatureExtractor

log = logging.getLogger(__name__)

# ── Project paths ─────────────────────────────────────────────────────────────

_ROOT         = Path(__file__).resolve().parents[3]   # project root
_SAVED_MODELS = _ROOT / "saved_models"
_FEATURES_DIR = _ROOT / "data" / "features"

# Scaler may live in either location depending on when preprocessing was run
_SCALER_CANDIDATES = [
    _FEATURES_DIR / "scaler.joblib",    # preprocessing.py writes here
    _SAVED_MODELS / "scaler.pkl",       # legacy / alternate path
    _FEATURES_DIR / "scaler.pkl",
]

# Fallback model search order when DB is unavailable
_FALLBACK_MODELS = [
    "RandomForest", "XGBoost", "LightGBM",
    "SVM", "LogisticRegression", "DecisionTree", "KNN", "NaiveBayes",
]

_MAX_URL_LENGTH = 2_048


# ─────────────────────────────────────────────────────────────────────────────
# PhishingPredictor
# ─────────────────────────────────────────────────────────────────────────────

class PhishingPredictor:
    """
    Singleton prediction engine: load once at startup, predict on every request.

    Attributes (set by _load)
    -------------------------
    _model       : fitted sklearn classifier or None
    _model_name  : str display name
    _scaler      : fitted StandardScaler or None
    _feature_names : list[str] — columns the model was trained on (38)
    _extractor   : URLFeatureExtractor instance
    _lock        : threading.Lock protecting reload
    """

    def __init__(self) -> None:
        self._model:        Any       = None
        self._model_name:   str       = "placeholder_v0"
        self._scaler:       Any       = None
        self._feature_names: list[str] = []
        self._extractor     = URLFeatureExtractor()
        self._lock          = threading.Lock()
        self._load()

    # ── Startup load ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load scaler + active model from disk (synchronous, called at startup)."""
        self._scaler, self._feature_names = self._load_scaler()
        self._model, self._model_name      = self._load_active_model()
        log.info(
            "[predictor] Ready — model=%s  features=%d  scaler=%s",
            self._model_name,
            len(self._feature_names),
            "yes" if self._scaler is not None else "no",
        )

    # ── Scaler loading ────────────────────────────────────────────────────────

    def _load_scaler(self) -> tuple[Any, list[str]]:
        """Return (scaler, feature_names).  Falls back gracefully."""
        for path in _SCALER_CANDIDATES:
            if path.exists():
                try:
                    scaler = joblib.load(path)
                    if hasattr(scaler, "feature_names_in_"):
                        names = list(scaler.feature_names_in_)
                    else:
                        # Fallback: all extractor features minus extraction_failed
                        names = [
                            f for f in URLFeatureExtractor.get_feature_names()
                            if f != "extraction_failed"
                        ]
                    log.info("[predictor] Scaler loaded from %s  (%d features)", path, len(names))
                    return scaler, names
                except Exception as exc:
                    log.warning("[predictor] Failed to load scaler at %s: %s", path, exc)

        log.warning("[predictor] No scaler found — using raw features.")
        names = [
            f for f in URLFeatureExtractor.get_feature_names()
            if f != "extraction_failed"
        ]
        return None, names

    # ── Model loading ─────────────────────────────────────────────────────────

    def _active_model_name_from_db(self) -> tuple[str | None, str | None]:
        """Query MySQL synchronously for the active model name and file path."""
        db_url = os.getenv("DATABASE_URL", "")
        if not db_url:
            return None, None
        try:
            from sqlalchemy import create_engine, text
            engine = create_engine(
                db_url.replace("mysql+aiomysql", "mysql+pymysql"),
                pool_pre_ping=True,
            )
            with engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT model_name, file_path FROM model_registry "
                        "WHERE is_active = 1 LIMIT 1"
                    )
                ).fetchone()
            if row:
                log.debug("[predictor] DB active model: %s  path=%s", row[0], row[1])
                return row[0], row[1]   # (name, file_path)
        except Exception as exc:
            log.debug("[predictor] DB lookup failed: %s", exc)
        return None, None

    def _resolve_model_path(self, name: str, db_file_path: str | None) -> Path | None:
        """Try several path variations to locate a .joblib model file."""
        candidates = []

        # 1. Exact DB file_path
        if db_file_path:
            candidates.append(Path(db_file_path))

        # 2. Standard locations by name
        for variant in [name, f"{name}_tuned"]:
            candidates += [
                _SAVED_MODELS / f"{variant}.joblib",
                _ROOT / f"{variant}.joblib",
            ]

        for p in candidates:
            if p.exists():
                return p
        return None

    def _load_active_model(self) -> tuple[Any, str]:
        """
        Load the active model.  Search order:
          1. model_registry (is_active=True)
          2. Fallback list (_FALLBACK_MODELS)
          3. Placeholder (no model file found)
        """
        # Try DB
        name, db_path = self._active_model_name_from_db()
        if name:
            path = self._resolve_model_path(name, db_path)
            if path:
                try:
                    model = joblib.load(path)
                    log.info("[predictor] Active model '%s' loaded from %s", name, path)
                    return model, name
                except Exception as exc:
                    log.warning("[predictor] Failed to load '%s': %s", name, exc)

        # Fallback list
        for candidate in _FALLBACK_MODELS:
            path = self._resolve_model_path(candidate, None)
            if path:
                try:
                    model = joblib.load(path)
                    log.info("[predictor] Fallback model '%s' loaded from %s", candidate, path)
                    return model, candidate
                except Exception as exc:
                    log.warning("[predictor] Fallback '%s' failed: %s", candidate, exc)

        log.warning("[predictor] No model found — placeholder active.")
        return None, "placeholder_v0"

    # ── Public: reload (called on model activation) ───────────────────────────

    def reload_model(self) -> str:
        """
        Re-read model_registry and swap the loaded model in memory.
        Thread-safe.  Returns the newly loaded model name.
        """
        with self._lock:
            old = self._model_name
            self._model, self._model_name = self._load_active_model()
            # Also clear the explainability service cache so it re-inits
            try:
                from app.services.explainer import clear_cache
                clear_cache()
            except Exception:
                pass
            log.info("[predictor] reload_model: %s → %s", old, self._model_name)
        return self._model_name

    # ── Internal: feature preparation ────────────────────────────────────────

    def _prepare_features(self, url: str) -> tuple[dict, np.ndarray, np.ndarray]:
        """
        Extract → align → scale features.

        Returns
        -------
        raw_features : dict  — full extractor output (for response payload)
        X_raw_model  : (1, n_features) unscaled array aligned to model columns
        X_input      : (1, n_features) scaled (or raw if no scaler) array
        """
        # Extract 39 features
        raw_features: dict = self._extractor.extract(url)

        # Align to the 38 (or n) columns the model expects
        all_names = URLFeatureExtractor.get_feature_names()  # 39
        feat_series = pd.Series(raw_features).reindex(all_names, fill_value=0)
        X_all = feat_series.values.reshape(1, -1)  # (1, 39)

        # Select only the columns in self._feature_names (as a DataFrame to
        # preserve column names, suppressing sklearn "no feature names" warnings)
        try:
            feat_df = pd.DataFrame(
                {col: [feat_series.get(col, 0)] for col in self._feature_names}
            )
            X_model = feat_df.values  # (1, n_model_features) ndarray for SHAP/numpy
        except Exception:
            col_idx = [all_names.index(c) for c in self._feature_names if c in all_names]
            X_model = X_all[:, col_idx]
            feat_df = pd.DataFrame(X_model, columns=self._feature_names)

        # Scale using the DataFrame so sklearn sees named features
        if self._scaler is not None:
            try:
                X_input = self._scaler.transform(feat_df)
            except Exception as exc:
                log.debug("[predictor] Scaler.transform failed: %s — using raw.", exc)
                X_input = X_model
        else:
            X_input = X_model

        return raw_features, X_model, X_input

    # ── Internal: SHAP explanation ────────────────────────────────────────────

    def _get_explanation(self, url: str, X_input_1d: np.ndarray) -> tuple[list[dict], str]:
        """
        Return (top_features, waterfall_b64).
        Never raises — returns ([], '') on any failure.
        """
        try:
            from app.services.explainer import get_explanation
            result = get_explanation(url, self._model, X_input_1d, self._feature_names)
            return result.get("top_features", []), result.get("explanation_plot", "")
        except Exception as exc:
            log.debug("[predictor] Explanation skipped: %s", exc)
            return [], ""

    # ── Internal: legacy SHAP list (shap_explanation field) ──────────────────

    def _build_legacy_shap(self, X_input: np.ndarray) -> list[dict]:
        """
        Produce the flat list[{feature, value, shap_value}] used by the
        existing shap_explanation field in ScanResponse / scan_history.
        """
        raw_vals = X_input[0].tolist()
        try:
            import shap
            if self._model is not None and hasattr(self._model, "predict_proba"):
                explainer = shap.TreeExplainer(self._model)
                sv_out    = explainer.shap_values(X_input)
                if isinstance(sv_out, list):
                    sv = sv_out[1][0]
                elif hasattr(sv_out, "ndim") and sv_out.ndim == 3:
                    sv = sv_out[0, :, 1]
                else:
                    sv = sv_out[0]
                return [
                    {
                        "feature":    fn,
                        "value":      round(rv, 6),
                        "shap_value": round(float(sv[i]), 6),
                    }
                    for i, (fn, rv) in enumerate(zip(self._feature_names, raw_vals))
                ]
        except Exception:
            pass

        # Proxy: feature_importances_ or |scaled value|
        imp: np.ndarray | None = getattr(
            self._model, "feature_importances_", None
        ) if self._model else None
        proxy = (imp / (imp.sum() or 1)) if imp is not None else np.abs(X_input[0])
        total = proxy.sum() or 1.0
        return [
            {
                "feature":    fn,
                "value":      round(rv, 6),
                "shap_value": round(float(proxy[i] / total), 6),
            }
            for i, (fn, rv) in enumerate(zip(self._feature_names, raw_vals))
        ]

    # ── Public: predict (synchronous, no DB) ─────────────────────────────────

    def predict(self, url: str) -> dict:
        """
        Full prediction pipeline (synchronous, no database I/O).

        Parameters
        ----------
        url : URL string to classify.  Must be non-empty after strip().

        Returns
        -------
        dict with keys:
          prediction       : "phishing" | "legitimate"
          confidence       : float [0, 1]
          risk_level       : "high" | "medium" | "low"
          features         : dict  — raw extractor output
          shap_explanation : list[dict]  — legacy flat list
          top_features     : list[dict]  — rich SHAP top-10 with direction
          explanation_plot : str  — base64 waterfall PNG
          model_used       : str
          extraction_failed: bool

        Raises
        ------
        ValueError : if url is empty after stripping whitespace.
        """
        # ── Validate ──────────────────────────────────────────────────────────
        url = (url or "").strip()
        if not url:
            raise ValueError("URL must not be empty.")

        # Clamp very long URLs (protect against memory/SHAP abuse)
        if len(url) > _MAX_URL_LENGTH:
            log.debug("[predictor] URL clamped from %d to %d chars.", len(url), _MAX_URL_LENGTH)
            url = url[:_MAX_URL_LENGTH]

        t0 = time.perf_counter()

        # ── Feature extraction ────────────────────────────────────────────────
        raw_features, X_raw, X_input = self._prepare_features(url)
        extraction_failed = bool(raw_features.get("extraction_failed", 0))

        # ── Placeholder path ──────────────────────────────────────────────────
        if self._model is None:
            seed       = int(hashlib.md5(url.encode()).hexdigest(), 16) % (2 ** 32)
            rng        = random.Random(seed)
            confidence = round(rng.uniform(0.55, 0.99), 4)
            prediction = rng.choice(["phishing", "legitimate"])
            risk_level = _risk_level(prediction, confidence)
            log.debug("[predictor] placeholder path for %s  (%.1fms)",
                      url[:60], (time.perf_counter() - t0) * 1000)
            return {
                "prediction":       prediction,
                "confidence":       confidence,
                "risk_level":       risk_level,
                "features":         raw_features,
                "shap_explanation": [],
                "top_features":     [],
                "explanation_plot": "",
                "model_used":       self._model_name,
                "extraction_failed": extraction_failed,
            }

        # ── Inference ─────────────────────────────────────────────────────────
        # Wrap in DataFrame so models fitted with feature names don't warn
        X_df = pd.DataFrame(X_input, columns=self._feature_names)
        with self._lock:
            label: int = int(self._model.predict(X_df)[0])
            if hasattr(self._model, "predict_proba"):
                proba      = self._model.predict_proba(X_df)[0]
                confidence = round(float(proba[label]), 4)
            elif hasattr(self._model, "decision_function"):
                df_val     = self._model.decision_function(X_df)[0]
                confidence = round(float(1 / (1 + np.exp(-abs(df_val)))), 4)
            else:
                confidence = 1.0 if label == 1 else 0.0

        prediction = "phishing" if label == 1 else "legitimate"
        risk_level = _risk_level(prediction, confidence)

        # ── Explanations ──────────────────────────────────────────────────────
        legacy_shap              = self._build_legacy_shap(X_input)
        top_features, expl_plot  = self._get_explanation(url, X_input[0])

        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.info(
            "[predictor] %s → %s  conf=%.3f  model=%s  (%.0fms)",
            url[:60], prediction, confidence, self._model_name, elapsed_ms,
        )

        return {
            "prediction":        prediction,
            "confidence":        confidence,
            "risk_level":        risk_level,
            "features":          raw_features,
            "shap_explanation":  legacy_shap,
            "top_features":      top_features,
            "explanation_plot":  expl_plot,
            "model_used":        self._model_name,
            "extraction_failed": extraction_failed,
        }

    # ── Public: async predict + DB save ──────────────────────────────────────

    async def predict_and_save(
        self,
        url: str,
        db,   # AsyncSession — typed loosely to avoid import cycle
    ) -> tuple[dict, Any]:
        """
        Run prediction in a thread pool (non-blocking), then persist the
        result to scan_history, and return (result_dict, ScanHistory_row).

        This is the method the scan endpoint should call.
        """
        from app.models.scan_history import ScanHistory

        # Run synchronous CPU work off the event loop
        loop   = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self.predict, url)

        row = ScanHistory(
            url              = url,
            prediction       = result["prediction"],
            confidence       = result["confidence"],
            model_used       = result["model_used"],
            features_json    = result["features"],
            shap_values_json = result["shap_explanation"],
            created_at       = datetime.utcnow(),
        )
        db.add(row)
        await db.commit()
        await db.refresh(row)
        return result, row


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton accessor
# ─────────────────────────────────────────────────────────────────────────────

_instance: PhishingPredictor | None = None


def get_predictor() -> PhishingPredictor:
    """
    Dependency-injection accessor.  Returns the singleton created at startup.
    Raises RuntimeError if called before the lifespan event has run.
    """
    if _instance is None:
        raise RuntimeError(
            "PhishingPredictor not initialised. "
            "Ensure the FastAPI lifespan event creates it before handling requests."
        )
    return _instance


def init_predictor() -> PhishingPredictor:
    """Create (or return) the global PhishingPredictor singleton."""
    global _instance
    if _instance is None:
        log.info("[predictor] Initialising singleton …")
        _instance = PhishingPredictor()
    return _instance


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _risk_level(prediction: str, confidence: float) -> str:
    """Map prediction + confidence to a human-readable risk level."""
    if prediction == "phishing":
        return "high"   if confidence >= 0.80 else "medium"
    return "low"
