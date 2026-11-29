"""Covariate drift detection using Population Stability Index (PSI) and Two-Sample KS Test."""

from __future__ import annotations

import math

import numpy as np

from sec_ml_drift.features import extract_lexical_dict
from sec_ml_drift.schemas import DriftReport, FeatureDriftMetric, URLSample

DRIFT_MONITORED_FEATURES: tuple[str, ...] = (
    "url_length",
    "query_length",
    "dot_count",
    "host_entropy",
    "digit_ratio",
)


def compute_psi(reference: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and target 1D distributions."""
    eps = 1e-4
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 4:
        lo = float(min(reference.min(), target.min()))
        hi = float(max(reference.max(), target.max()))
        if hi <= lo:
            return 0.0
        edges = np.linspace(lo, hi, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(reference, bins=edges)
    tgt_hist, _ = np.histogram(target, bins=edges)

    ref_pct = np.maximum(ref_hist / max(len(reference), 1), eps)
    tgt_pct = np.maximum(tgt_hist / max(len(target), 1), eps)
    return float(np.sum((tgt_pct - ref_pct) * np.log(tgt_pct / ref_pct)))


def compute_ks_two_sample(reference: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic D and asymptotic p-value."""
    n1, n2 = len(reference), len(target)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    combined = np.sort(np.concatenate([reference, target]))
    cdf1 = np.searchsorted(np.sort(reference), combined, side="right") / n1
    cdf2 = np.searchsorted(np.sort(target), combined, side="right") / n2
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))

    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 0.0:
        return d_stat, 1.0

    p_val = 2.0 * sum(((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam)) for k in range(1, 20))
    return d_stat, max(0.0, min(1.0, p_val))


def analyze_drift(
    reference_samples: list[URLSample],
    target_samples: list[URLSample],
    reference_name: str = "clean_test",
    target_name: str = "drift_test",
) -> DriftReport:
    """Run PSI and KS drift tests across monitored lexical features."""
    ref_dicts = [extract_lexical_dict(s.url, hardened=False) for s in reference_samples]
    tgt_dicts = [extract_lexical_dict(s.url, hardened=False) for s in target_samples]

    feature_metrics: list[FeatureDriftMetric] = []
    for fname in DRIFT_MONITORED_FEATURES:
        ref_arr = np.array([d[fname] for d in ref_dicts], dtype=np.float64)
        tgt_arr = np.array([d[fname] for d in tgt_dicts], dtype=np.float64)
        psi = compute_psi(ref_arr, tgt_arr)
        ks_stat, ks_p = compute_ks_two_sample(ref_arr, tgt_arr)

        if psi >= 0.25:
            sev = "severe"
        elif psi >= 0.10:
            sev = "moderate"
        else:
            sev = "none"

        feature_metrics.append(
            FeatureDriftMetric(
                feature_name=fname,
                psi=psi,
                psi_severity=sev,
                ks_statistic=ks_stat,
                ks_p_value=ks_p,
                drifted=(psi >= 0.10 or ks_p < 0.01),
            )
        )

    max_psi = max((m.psi for m in feature_metrics), default=0.0)
    drifted_count = sum(1 for m in feature_metrics if m.drifted)
    return DriftReport(
        reference_split=reference_name,
        target_split=target_name,
        overall_psi_max=max_psi,
        drifted_features=drifted_count,
        features=feature_metrics,
    )
