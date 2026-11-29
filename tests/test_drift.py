"""Tests for PSI, KS two-sample drift detection, and adversarial URL perturbations."""

import numpy as np

from sec_ml_drift.dataset import generate_dataset
from sec_ml_drift.drift import analyze_drift, compute_ks_two_sample, compute_psi
from sec_ml_drift.perturbations import perturb_homoglyph, perturb_leet_and_encoding


def test_psi_and_ks_distinguish_identical_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=300)
    same = rng.normal(0.0, 1.0, size=300)
    shifted = rng.normal(2.5, 1.0, size=300)

    assert compute_psi(ref, same) < 0.1
    assert compute_psi(ref, shifted) > 0.25

    _, p_same = compute_ks_two_sample(ref, same)
    d_shift, p_shift = compute_ks_two_sample(ref, shifted)
    assert p_same > 0.05
    assert d_shift > 0.5 and p_shift < 1e-6


def test_analyze_drift_detects_shift_in_drift_split() -> None:
    _, clean_s, drift_s = generate_dataset(seed=42)
    report = analyze_drift(clean_s, drift_s)
    assert report.overall_psi_max >= 0.25
    assert report.drifted_features >= 2


def test_perturbations_modify_hostname_and_keywords() -> None:
    url = "http://okta-login-123.tk/auth/verify"
    homo = perturb_homoglyph(url)
    leet = perturb_leet_and_encoding(url)
    assert homo != url
    assert any(ord(ch) > 127 for ch in homo)
    assert "%2e" in leet
