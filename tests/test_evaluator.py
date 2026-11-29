"""Tests for ROC-AUC, ECE, benchmark evaluation, McNemar's test, and deployment gate."""

import numpy as np

from sec_ml_drift.evaluator import compute_ece, compute_roc_auc, format_markdown_report, run_benchmark
from sec_ml_drift.schemas import GateConfig


def test_roc_auc_and_ece_perfect_predictions() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.05, 0.1, 0.9, 0.95])
    assert compute_roc_auc(y, scores) == 1.0
    assert compute_ece(y, scores) < 0.1


def test_hardened_model_outperforms_baseline_under_evasion_and_passes_gate() -> None:
    gate = GateConfig(min_recall=0.90, max_fpr=0.05, min_roc_auc=0.92, max_ece=0.15)
    report = run_benchmark(gate_config=gate, seed=42)

    by_key = {(m.split_name, m.model_name): m for m in report.metrics}
    base_adv = by_key[("adversarial_evasion", "baseline")]
    hard_adv = by_key[("adversarial_evasion", "adversarial_hardened")]
    base_drift = by_key[("drift_test", "baseline")]
    hard_drift = by_key[("drift_test", "adversarial_hardened")]

    assert hard_adv.recall > base_adv.recall
    assert hard_drift.false_positive_rate < base_drift.false_positive_rate
    assert hard_adv.false_positive_rate <= 0.05
    assert hard_adv.roc_auc >= 0.95

    adv_sig = next(s for s in report.significance_tests if s.split_name == "adversarial_evasion")
    assert adv_sig.statistically_significant is True
    assert adv_sig.p_value < 0.05

    hard_gates = [g for g in report.gate_results if g.model_name == "adversarial_hardened"]
    assert all(g.passed for g in hard_gates), f"Hardened gate failures: {hard_gates}"

    md = format_markdown_report(report)
    assert "McNemar" in md
    assert "Covariate Drift Analysis" in md
