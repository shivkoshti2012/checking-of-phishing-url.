"""
URLFeatureExtractor — backend copy
===================================
Identical to ml/src/features/extractor.py.
Kept as a standalone file so the FastAPI app has no dependency on the ml package.

When the ml implementation changes, sync this file manually or via a shared script.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Any
from urllib.parse import urlparse

import tldextract


# ── Static reference sets ─────────────────────────────────────────────────────

_SHORTENERS: frozenset[str] = frozenset({
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "bit.do", "rb.gy", "cutt.ly", "shorturl.at",
    "tiny.cc", "snip.ly", "bl.ink", "shorte.st", "mcaf.ee", "su.pr",
    "clck.ru", "short.io", "rebrand.ly",
})

_SUSPICIOUS_TLDS: frozenset[str] = frozenset({
    "tk", "ml", "ga", "cf", "xyz", "top", "buzz", "club", "work",
    "party", "gq", "link", "online", "site", "website", "live", "vip",
})

_BRANDS: dict[str, frozenset[str]] = {
    "paypal":         frozenset({"paypal.com"}),
    "google":         frozenset({"google.com", "google.co.uk", "google.ca"}),
    "apple":          frozenset({"apple.com", "icloud.com"}),
    "microsoft":      frozenset({"microsoft.com", "live.com", "outlook.com", "office.com"}),
    "amazon":         frozenset({"amazon.com", "amazon.co.uk", "amazon.de"}),
    "netflix":        frozenset({"netflix.com"}),
    "facebook":       frozenset({"facebook.com", "fb.com"}),
    "instagram":      frozenset({"instagram.com"}),
    "twitter":        frozenset({"twitter.com", "x.com"}),
    "linkedin":       frozenset({"linkedin.com"}),
    "ebay":           frozenset({"ebay.com", "ebay.co.uk"}),
    "bank":           frozenset(),
    "chase":          frozenset({"chase.com"}),
    "wellsfargo":     frozenset({"wellsfargo.com"}),
    "citibank":       frozenset({"citibank.com", "citi.com"}),
    "bankofamerica":  frozenset({"bankofamerica.com"}),
    "dropbox":        frozenset({"dropbox.com"}),
    "yahoo":          frozenset({"yahoo.com"}),
}

_IPV4_RE    = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)
_HEX_RE     = re.compile(r"%[0-9a-fA-F]{2}")
_PUNYCODE_RE = re.compile(r"\bxn--", re.IGNORECASE)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _is_ip(hostname: str) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]")
    if _IPV4_RE.match(host):
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _zero_features(url: str) -> dict[str, Any]:
    names = URLFeatureExtractor.get_feature_names()
    d: dict[str, Any] = {name: 0 for name in names}
    d["url"] = url
    d["extraction_failed"] = 1
    return d


# ── Main class ────────────────────────────────────────────────────────────────

class URLFeatureExtractor:
    """Extracts 39 structured features from a URL string."""

    _FEATURE_NAMES: list[str] = [
        "url_length", "hostname_length", "path_length", "query_length",
        "fragment_length", "num_dots", "num_hyphens", "num_underscores",
        "num_slashes", "num_question_marks", "num_equals", "num_at_symbols",
        "num_ampersands", "num_exclamation", "num_tilde", "num_percent",
        "num_digits", "digit_ratio", "letter_ratio", "special_char_ratio",
        "shannon_entropy",
        "subdomain_count", "domain_length", "tld_length", "has_ip_address",
        "is_https", "has_port", "has_www", "domain_has_hyphen",
        "has_at_symbol", "has_double_slash_redirect", "is_shortened_url",
        "has_hex_encoding", "has_suspicious_tld", "contains_brand_name",
        "prefix_suffix_in_domain", "url_depth", "has_punycode",
        "extraction_failed",
    ]

    @staticmethod
    def get_feature_names() -> list[str]:
        return list(URLFeatureExtractor._FEATURE_NAMES)

    def extract(self, url: str) -> dict[str, Any]:
        try:
            return self._extract_safe(url)
        except Exception:  # noqa: BLE001
            return _zero_features(url)

    def _extract_safe(self, url: str) -> dict[str, Any]:
        raw = url.strip()
        if not raw:
            return _zero_features(url)

        parsed    = urlparse(raw)
        extracted = tldextract.extract(raw)

        hostname = parsed.hostname or ""
        path     = parsed.path     or ""
        query    = parsed.query    or ""
        fragment = parsed.fragment or ""
        full_url = raw

        feats: dict[str, Any] = {"url": raw, "extraction_failed": 0}

        n           = len(full_url)
        num_digits  = sum(c.isdigit() for c in full_url)
        num_letters = sum(c.isalpha() for c in full_url)
        num_special = n - num_digits - num_letters

        feats["url_length"]          = n
        feats["hostname_length"]     = len(hostname)
        feats["path_length"]         = len(path)
        feats["query_length"]        = len(query)
        feats["fragment_length"]     = len(fragment)
        feats["num_dots"]            = full_url.count(".")
        feats["num_hyphens"]         = full_url.count("-")
        feats["num_underscores"]     = full_url.count("_")
        feats["num_slashes"]         = full_url.count("/")
        feats["num_question_marks"]  = full_url.count("?")
        feats["num_equals"]          = full_url.count("=")
        feats["num_at_symbols"]      = full_url.count("@")
        feats["num_ampersands"]      = full_url.count("&")
        feats["num_exclamation"]     = full_url.count("!")
        feats["num_tilde"]           = full_url.count("~")
        feats["num_percent"]         = full_url.count("%")
        feats["num_digits"]          = num_digits
        feats["digit_ratio"]         = round(num_digits  / n, 6) if n else 0.0
        feats["letter_ratio"]        = round(num_letters / n, 6) if n else 0.0
        feats["special_char_ratio"]  = round(num_special / n, 6) if n else 0.0
        feats["shannon_entropy"]     = round(_shannon_entropy(full_url), 6)

        subdomain = extracted.subdomain or ""
        domain    = extracted.domain    or ""
        suffix    = extracted.suffix    or ""

        sub_parts = [p for p in subdomain.split(".") if p]
        feats["subdomain_count"]   = len(sub_parts)
        feats["domain_length"]     = len(domain)
        feats["tld_length"]        = len(suffix)
        feats["has_ip_address"]    = int(_is_ip(hostname))
        feats["is_https"]          = int(parsed.scheme.lower() == "https")
        feats["has_port"]          = int(bool(parsed.port))
        feats["has_www"]           = int(subdomain.lower().startswith("www"))
        feats["domain_has_hyphen"] = int("-" in domain)

        feats["has_at_symbol"]             = int("@" in full_url)
        feats["has_double_slash_redirect"] = int("//" in path)

        registered = f"{domain}.{suffix}".lower() if domain and suffix else ""
        feats["is_shortened_url"]  = int(registered in _SHORTENERS)
        feats["has_hex_encoding"]  = int(bool(_HEX_RE.search(full_url)))
        feats["has_suspicious_tld"] = int(suffix.lower() in _SUSPICIOUS_TLDS)
        feats["contains_brand_name"] = self._check_brand_impersonation(
            full_url.lower(), domain.lower(), suffix.lower()
        )
        feats["prefix_suffix_in_domain"] = int("-" in domain)
        feats["url_depth"]   = len([p for p in path.split("/") if p])
        feats["has_punycode"] = int(bool(_PUNYCODE_RE.search(hostname)))

        return feats

    @staticmethod
    def _check_brand_impersonation(url_lower: str, domain: str, suffix: str) -> int:
        registered = f"{domain}.{suffix}" if domain and suffix else domain
        for brand, official_domains in _BRANDS.items():
            if brand not in url_lower:
                continue
            if official_domains and registered in official_domains:
                continue
            return 1
        return 0
