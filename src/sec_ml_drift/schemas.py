"""Pydantic schemas for datasets, evaluation metrics, drift tests, and CI deployment gates."""

from __future__ import annotations

from pydantic import BaseModel, Field


class URLSample(BaseModel):
    sample_id: str
    url: str
    label: int  # 1 = malicious/phishing, 0 = benign
    split: str = "clean"
    attack_type: str = "none"


class EvalMetrics(BaseModel):
    model_name: str
    split_name: str
    total: int
    positives: int
    negatives: int
    accuracy: float
    precision: float
    recall: float
    false_positive_rate: float
    f1_score: float
    roc_auc: float
    ece: float
    recall_ci_low: float
    recall_ci_high: float
    fpr_ci_low: float
    fpr_ci_high: float


class FeatureDriftMetric(BaseModel):
    feature_name: str
    psi: float
    psi_severity: str
    ks_statistic: float
    ks_p_value: float
    drifted: bool


class DriftReport(BaseModel):
    reference_split: str
    target_split: str
    overall_psi_max: float
    drifted_features: int
    features: list[FeatureDriftMetric] = Field(default_factory=list)


class SignificanceResult(BaseModel):
    split_name: str
    baseline_model: str
    candidate_model: str
    baseline_accuracy: float
    candidate_accuracy: float
    mcnemar_chi2: float
    p_value: float
    statistically_significant: bool


class GateConfig(BaseModel):
    min_recall: float = 0.85
    max_fpr: float = 0.05
    min_roc_auc: float = 0.90
    max_ece: float = 0.12


class GateResult(BaseModel):
    model_name: str
    split_name: str
    passed: bool
    failures: list[str] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    metrics: list[EvalMetrics] = Field(default_factory=list)
    drift_reports: list[DriftReport] = Field(default_factory=list)
    significance_tests: list[SignificanceResult] = Field(default_factory=list)
    gate_results: list[GateResult] = Field(default_factory=list)
