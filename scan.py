"""
schemas/scan.py
===============
Pydantic request/response models for the scan endpoints.

URL validation rules (applied in order):
1. Strip surrounding whitespace
2. Reject empty strings
3. Reject URLs longer than MAX_URL_LENGTH characters (before normalization)
4. Auto-prepend ``http://`` when the scheme is missing
5. Reject unsupported schemes (anything other than http / https)
6. Reject strings that cannot be parsed as a URL
7. Reject unicode-only hostnames with no dot (e.g. "hello") that are clearly
   not network addresses — the feature extractor handles the rest.
"""

import re
from pydantic import BaseModel, field_validator

# Hard upper bound — the predictor also clamps, but we catch it earlier here
MAX_URL_LENGTH = 5_000

# Minimal scheme pattern
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", re.ASCII)

# Accepted schemes
_ACCEPTED_SCHEMES = {"http", "https"}

# Very permissive hostname pattern — lets the feature extractor handle details
_HAS_DOMAIN_RE = re.compile(
    r"^(https?://)?"                   # optional scheme
    r"("
    r"\d{1,3}(\.\d{1,3}){3}"          # IPv4
    r"|"
    r"localhost"                        # localhost
    r"|"
    r"[a-zA-Z0-9\u0080-\uFFFF]"        # domain start (inc. unicode)
    r"[a-zA-Z0-9\u0080-\uFFFF.\-]*"    # domain body
    r"\."                              # must contain at least one dot
    r"[a-zA-Z]{2,}"                    # TLD
    r")",
    re.IGNORECASE,
)


def _normalize_url(raw: str) -> str:
    """
    Apply pre-validation normalisation to a raw URL string:
    - Strip whitespace
    - Lower-case the scheme portion only
    - Prepend ``http://`` when no scheme is present
    """
    url = raw.strip()

    # If no recognized scheme, prepend http://
    if not _SCHEME_RE.match(url):
        url = "http://" + url

    return url


class ScanRequest(BaseModel):
    url: str

    @field_validator("url", mode="before")
    @classmethod
    def validate_url(cls, v: object) -> str:
        if not isinstance(v, str):
            raise ValueError("url must be a string")

        raw = v.strip()

        # ── 1. Non-empty ────────────────────────────────────────────────────
        if not raw:
            raise ValueError("URL must not be empty.")

        # ── 2. Length guard (before normalization) ──────────────────────────
        if len(raw) > MAX_URL_LENGTH:
            raise ValueError(
                f"URL is too long ({len(raw):,} characters). "
                f"Maximum allowed length is {MAX_URL_LENGTH:,} characters."
            )

        # ── 3. Normalize ────────────────────────────────────────────────────
        url = _normalize_url(raw)

        # ── 4. Scheme whitelist ─────────────────────────────────────────────
        scheme = url.split("://", 1)[0].lower()
        if scheme not in _ACCEPTED_SCHEMES:
            raise ValueError(
                f"Unsupported URL scheme '{scheme}'. "
                f"Only http:// and https:// are accepted."
            )

        # ── 5. Basic structure check ─────────────────────────────────────────
        # Must have something that looks like a hostname/IP after the scheme
        if not _HAS_DOMAIN_RE.match(url):
            raise ValueError(
                "URL does not contain a valid hostname or IP address. "
                "Example: https://example.com or http://192.168.1.1/path"
            )

        return url


class ScanResponse(BaseModel):
    id: int
    url: str
    prediction: str
    confidence: float
    risk_level: str
    features: dict
    shap_explanation: list[dict]
    model_used: str
    scanned_at: str
    # Rich explainability fields (populated when SHAP is available)
    top_features: list[dict] = []
    explanation_plot: str = ""

    model_config = {"from_attributes": True}
