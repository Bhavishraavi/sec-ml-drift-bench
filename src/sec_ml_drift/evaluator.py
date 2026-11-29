"""Statistical evaluation, ROC-AUC, ECE calibration, bootstrap CIs, McNemar's test, and CI gates."""

from __future__ import annotations

import math

import numpy as np

from sec_ml_drift.classifier import ThreatClassifier
from sec_ml_drift.dataset import generate_dataset
from sec_ml_drift.drift import analyze_drift
from sec_ml_drift.perturbations import generate_adversarial_split
from sec_ml_drift.schemas import (
    BenchmarkReport,
    EvalMetrics,
    GateConfig,
    GateResult,
    SignificanceResult,
    URLSample,
)


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute exact trapezoidal ROC-AUC from labels and continuous probabilities."""
    pos_count = int((y_true == 1).sum())
    neg_count = int((y_true == 0).sum())
    if pos_count == 0 or neg_count == 0:
        return 0.5

    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    tpr = np.concatenate(([0.0], tps / pos_count))
    fpr = np.concatenate(([0.0], fps / neg_count))
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (int(mask.sum()) / n) * abs(acc - conf)
    return ece


def bootstrap_rate_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_label: int,
    positive_pred: int = 1,
    n_boot: int = 400,
    seed: int = 7,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap CI for recall (target_label=1) or FPR (target_label=0)."""
    idx_pool = np.where(y_true == target_label)[0]
    if len(idx_pool) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    vals = (y_pred[idx_pool] == positive_pred).astype(np.float64)
    samples = rng.choice(vals, size=(n_boot, len(vals)), replace=True)
    rates = samples.mean(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def mcnemar_paired(base_correct: np.ndarray, cand_correct: np.ndarray) -> tuple[float, float]:
    """Paired McNemar's test on boolean correctness arrays."""
    b = int(np.sum((~base_correct) & cand_correct))
    c = int(np.sum(base_correct & (~cand_correct)))
    n_disc = b + c
    if n_disc == 0:
        return 0.0, 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) >= 1 else 0.0
    if n_disc < 25:
        k_min = min(b, c)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, k) * (0.5**n_disc) for k in range(k_min + 1)))
    else:
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p_val


def evaluate_model(
    model: ThreatClassifier,
    samples: list[URLSample],
    split_name: str,
    threshold: float = 0.5,
) -> tuple[EvalMetrics, np.ndarray]:
    """Evaluate a fitted classifier on a dataset split and return metrics + boolean correctness."""
    urls = [s.url for s in samples]
    y_true = np.array([s.label for s in samples], dtype=int)
    y_prob = model.predict_proba(urls)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    auc = compute_roc_auc(y_true, y_prob)
    ece = compute_ece(y_true, y_prob)

    rec_lo, rec_hi = bootstrap_rate_ci(y_true, y_pred, target_label=1)
    fpr_lo, fpr_hi = bootstrap_rate_ci(y_true, y_pred, target_label=0)

    metrics = EvalMetrics(
        model_name=model.name,
        split_name=split_name,
        total=len(y_true),
        positives=tp + fn,
        negatives=fp + tn,
        accuracy=acc,
        precision=prec,
        recall=rec,
        false_positive_rate=fpr,
        f1_score=f1,
        roc_auc=auc,
        ece=ece,
        recall_ci_low=rec_lo,
        recall_ci_high=rec_hi,
        fpr_ci_low=fpr_lo,
        fpr_ci_high=fpr_hi,
    )
    return metrics, (y_pred == y_true)


def check_deployment_gate(metrics: EvalMetrics, gate: GateConfig) -> GateResult:
    """Validate whether a model meets deployment thresholds on a given split."""
    failures: list[str] = []
    if metrics.recall < gate.min_recall:
        failures.append(f"recall {metrics.recall:.3f} < {gate.min_recall:.3f}")
    if metrics.false_positive_rate > gate.max_fpr:
        failures.append(f"fpr {metrics.false_positive_rate:.3f} > {gate.max_fpr:.3f}")
    if metrics.roc_auc < gate.min_roc_auc:
        failures.append(f"roc_auc {metrics.roc_auc:.3f} < {gate.min_roc_auc:.3f}")
    if metrics.ece > gate.max_ece:
        failures.append(f"ece {metrics.ece:.3f} > {gate.max_ece:.3f}")

    return GateResult(
        model_name=metrics.model_name,
        split_name=metrics.split_name,
        passed=not failures,
        failures=failures,
    )


def run_benchmark(gate_config: GateConfig | None = None, seed: int = 42) -> BenchmarkReport:
    """Train baseline vs. hardened classifiers and evaluate clean, drift, and adversarial splits."""
    gate = gate_config or GateConfig()
    train_s, clean_s, drift_s = generate_dataset(seed=seed)
    adv_s = generate_adversarial_split(clean_s, seed=seed + 100)

    baseline = ThreatClassifier(name="baseline", hardened=False).fit(train_s, augment_adversarial=False)
    hardened = ThreatClassifier(name="adversarial_hardened", hardened=True).fit(train_s, augment_adversarial=True)

    splits = [
        ("clean_test", clean_s),
        ("drift_test", drift_s),
        ("adversarial_evasion", adv_s),
    ]

    all_metrics: list[EvalMetrics] = []
    sig_tests: list[SignificanceResult] = []
    gate_results: list[GateResult] = []

    for split_name, split_samples in splits:
        m_base, corr_base = evaluate_model(baseline, split_samples, split_name)
        m_hard, corr_hard = evaluate_model(hardened, split_samples, split_name)
        all_metrics.extend([m_base, m_hard])

        chi2, p_val = mcnemar_paired(corr_base, corr_hard)
        sig_tests.append(
            SignificanceResult(
                split_name=split_name,
                baseline_model=baseline.name,
                candidate_model=hardened.name,
                baseline_accuracy=m_base.accuracy,
                candidate_accuracy=m_hard.accuracy,
                mcnemar_chi2=chi2,
                p_value=p_val,
                statistically_significant=p_val < 0.05,
            )
        )

        gate_results.append(check_deployment_gate(m_base, gate))
        gate_results.append(check_deployment_gate(m_hard, gate))

    drift_reports = [
        analyze_drift(clean_s, drift_s, reference_name="clean_test", target_name="drift_test"),
        analyze_drift(clean_s, adv_s, reference_name="clean_test", target_name="adversarial_evasion"),
    ]

    return BenchmarkReport(
        metrics=all_metrics,
        drift_reports=drift_reports,
        significance_tests=sig_tests,
        gate_results=gate_results,
    )


def format_markdown_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport into a Markdown table summary."""
    lines = [
        "# Security ML Robustness & Drift Evaluation Report",
        "",
        "## Model Performance Across Clean, Drift & Adversarial Splits",
        "",
        "| Split | Model | Recall (95% CI) | FPR (95% CI) | ROC-AUC | ECE | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in report.metrics:
        rec_s = f"{m.recall * 100:.1f}% ({m.recall_ci_low * 100:.1f}–{m.recall_ci_high * 100:.1f}%)"
        fpr_s = f"{m.false_positive_rate * 100:.1f}% ({m.fpr_ci_low * 100:.1f}–{m.fpr_ci_high * 100:.1f}%)"
        lines.append(
            f"| `{m.split_name}` | `{m.model_name}` | {rec_s} | {fpr_s} | "
            f"{m.roc_auc:.3f} | {m.ece:.3f} | {m.f1_score:.3f} |"
        )

    lines.extend([
        "",
        "## Covariate Drift Analysis (PSI & Two-Sample KS Test vs. `clean_test`)",
        "",
        "| Target Split | Feature | PSI | PSI Severity | KS D-stat | KS p-value | Drifted |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for dr in report.drift_reports:
        for f in dr.features:
            lines.append(
                f"| `{dr.target_split}` | `{f.feature_name}` | {f.psi:.3f} | {f.psi_severity} | "
                f"{f.ks_statistic:.3f} | {f.ks_p_value:.2e} | {'Yes' if f.drifted else 'No'} |"
            )

    lines.extend([
        "",
        "## Paired Significance (McNemar's Test: `adversarial_hardened` vs. `baseline`)",
        "",
        "| Split | Baseline Acc | Hardened Acc | McNemar chi2 | p-value | Significant (p < 0.05) |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for s in report.significance_tests:
        lines.append(
            f"| `{s.split_name}` | {s.baseline_accuracy * 100:.1f}% | {s.candidate_accuracy * 100:.1f}% | "
            f"{s.mcnemar_chi2:.2f} | {s.p_value:.2e} | {'Yes' if s.statistically_significant else 'No'} |"
        )

    lines.extend([
        "",
        "## CI/CD Deployment Gate Status",
        "",
        "| Split | Model | Gate Passed | Notes |",
        "| --- | --- | --- | --- |",
    ])
    for g in report.gate_results:
        notes = "; ".join(g.failures) if g.failures else "All thresholds met"
        lines.append(f"| `{g.split_name}` | `{g.model_name}` | {'PASS' if g.passed else 'FAIL'} | {notes} |")

    return "\n".join(lines) + "\n"
