"""Lexical, structural, and character n-gram URL feature extraction."""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from collections import Counter
from urllib.parse import unquote, urlparse

import numpy as np

CONFUSABLE_TO_ASCII = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u0456": "i", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0410": "A", "\u0415": "E", "\u0406": "I", "\u041e": "O", "\u0420": "P", "\u0421": "C",
})

DE_LEET_TABLE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s"})

SUSPICIOUS_TLDS = frozenset({"tk", "ml", "ga", "xyz", "top", "click", "cfd", "sbs", "zip", "mov", "quest"})
TRUSTED_DOMAINS = frozenset({
    "github.com", "python.org", "amazon.com", "mozilla.org", "kubernetes.io",
    "google.com", "pypi.org", "tiangolo.com", "numpy.org", "arxiv.org",
})
PHISH_KEYWORDS = ("login", "verify", "secure", "update", "signin", "account", "unlock", "billing", "oauth2", "sso")
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?$")

LEXICAL_FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "digit_ratio",
    "host_entropy",
    "is_https",
    "is_ip_host",
    "suspicious_tld",
    "brand_keyword_hits",
    "has_non_ascii_homoglyph",
    "is_trusted_root_domain",
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def extract_lexical_dict(url: str, hardened: bool = False) -> dict[str, float]:
    """Extract named lexical security features from a URL."""
    raw_non_ascii = float(any(ord(ch) > 127 for ch in url) or "xn--" in url.lower())

    proc_url = url
    if hardened:
        proc_url = unquote(proc_url)
        proc_url = unicodedata.normalize("NFKC", proc_url).translate(CONFUSABLE_TO_ASCII)

    parsed = urlparse(proc_url)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    query = parsed.query.lower()

    host_only = host.split(":")[0]
    parts = [p for p in host_only.split(".") if p]
    tld = parts[-1] if parts else ""
    root_domain = ".".join(parts[-2:]) if len(parts) >= 2 else host_only

    text_for_keywords = f"{host} {path} {query}"
    if hardened:
        text_for_keywords = text_for_keywords.translate(DE_LEET_TABLE)

    digits = sum(c.isdigit() for c in proc_url)
    kw_hits = sum(1 for kw in PHISH_KEYWORDS if kw in text_for_keywords)

    return {
        "url_length": float(len(proc_url)),
        "host_length": float(len(host_only)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "dot_count": float(host_only.count(".")),
        "hyphen_count": float(host_only.count("-")),
        "digit_ratio": digits / max(len(proc_url), 1),
        "host_entropy": _shannon_entropy(host_only),
        "is_https": 1.0 if parsed.scheme.lower() == "https" else 0.0,
        "is_ip_host": 1.0 if IP_HOST_RE.match(host) else 0.0,
        "suspicious_tld": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "brand_keyword_hits": float(kw_hits),
        "has_non_ascii_homoglyph": raw_non_ascii if hardened else 0.0,
        "is_trusted_root_domain": 1.0 if (hardened and root_domain in TRUSTED_DOMAINS) else 0.0,
    }


def vectorize_urls(urls: list[str], hardened: bool = False, ngram_dim: int = 96) -> np.ndarray:
    """Combine named lexical features and L2-normalized host/path char 3-gram features."""
    n = len(urls)
    lex_dim = len(LEXICAL_FEATURE_NAMES)
    mat = np.zeros((n, lex_dim + ngram_dim), dtype=np.float64)

    for row_idx, url in enumerate(urls):
        lex = extract_lexical_dict(url, hardened=hardened)
        for col_idx, name in enumerate(LEXICAL_FEATURE_NAMES):
            mat[row_idx, col_idx] = lex[name]

        proc = url
        if hardened:
            proc = unquote(proc)
            proc = unicodedata.normalize("NFKC", proc).translate(CONFUSABLE_TO_ASCII).translate(DE_LEET_TABLE)
        parsed = urlparse(proc.lower())
        target = f"{parsed.netloc}{parsed.path}"
        ng_vec = np.zeros(ngram_dim, dtype=np.float64)
        for i in range(max(len(target) - 2, 0)):
            gram = target[i : i + 3]
            idx = zlib.crc32(gram.encode("utf-8")) % ngram_dim
            ng_vec[idx] += 1.0
        norm = float(np.linalg.norm(ng_vec))
        if norm > 0.0:
            ng_vec /= norm
        mat[row_idx, lex_dim:] = ng_vec

    return mat
