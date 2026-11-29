"""FastAPI service exposing URL threat prediction and drift/robustness benchmark evaluation."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from sec_ml_drift.classifier import ThreatClassifier
from sec_ml_drift.dataset import generate_dataset
from sec_ml_drift.evaluator import run_benchmark
from sec_ml_drift.schemas import BenchmarkReport, GateConfig

app = FastAPI(
    title="Security ML Drift & Robustness API",
    version="0.1.0",
    description="Threat-detection URL classifier and statistical drift/evasion benchmark API.",
)


class PredictRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1)
    model_type: str = "adversarial_hardened"


class PredictionItem(BaseModel):
    url: str
    malicious_probability: float
    predicted_label: int


@lru_cache(maxsize=1)
def get_models() -> dict[str, ThreatClassifier]:
    train_s, _, _ = generate_dataset(seed=42)
    return {
        "baseline": ThreatClassifier("baseline", hardened=False).fit(train_s, augment_adversarial=False),
        "adversarial_hardened": ThreatClassifier("adversarial_hardened", hardened=True).fit(
            train_s, augment_adversarial=True
        ),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=list[PredictionItem])
def predict(req: PredictRequest) -> list[PredictionItem]:
    models = get_models()
    clf = models.get(req.model_type, models["adversarial_hardened"])
    probs = clf.predict_proba(req.urls)
    return [
        PredictionItem(url=u, malicious_probability=float(p), predicted_label=int(p >= 0.5))
        for u, p in zip(req.urls, probs)
    ]


@app.post("/benchmark", response_model=BenchmarkReport)
def benchmark_endpoint(gate: GateConfig | None = None) -> BenchmarkReport:
    return run_benchmark(gate_config=gate)
