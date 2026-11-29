# Security ML Robustness & Drift Benchmark (`sec-ml-drift-bench`)

[![CI](https://github.com/Bhavishraavi/sec-ml-drift-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Bhavishraavi/sec-ml-drift-bench/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Tests](https://img.shields.io/badge/tests-8%20passed-brightgreen.svg)

Adversarial evasion, covariate drift, probability calibration, and CI/CD deployment-gate evaluation suite for **malicious URL / phishing threat-detection classifiers**.

Compares a standard **baseline** classifier against an **adversarial-hardened** classifier (homoglyph folding, URL percent-decoding, de-leeting, trusted root-domain grounding, and balanced adversarial augmentation) across clean, covariate-drifted, and evasion-perturbed splits.

---

## Evaluation Pipeline

```mermaid
flowchart LR
    DS[URL Dataset Generator<br/>train · clean_test · drift_test] --> ADV[Adversarial Evasion Perturbations<br/>Homoglyphs · Subdomain Padding · Leet/%2e]
    DS --> FEAT[Lexical + Char 3-gram Vectorizer]
    ADV --> FEAT
    FEAT --> CLF[Baseline vs. Adversarial-Hardened<br/>L2 Logistic Regression]
    CLF --> STAT[Metrics & Statistical Tests<br/>Recall · FPR · ROC-AUC · ECE · Bootstrap CIs · McNemar]
    DS --> DRIFT[Drift Monitors<br/>PSI & Two-Sample KS Test]
    STAT --> GATE[CI/CD Deployment Gate<br/>min_recall · max_fpr · min_auc · max_ece]
```

---

## Observed Benchmark Results

Executed via `sec-ml-bench run --min-recall 0.90 --max-fpr 0.05 --min-auc 0.92 --enforce-hardened-gate`:

| Split | Model | Recall (95% CI) | FPR (95% CI) | ROC-AUC | ECE | F1 | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `clean_test` | `baseline` | 100.0% (100.0–100.0%) | 0.0% (0.0–0.0%) | 1.000 | 0.009 | 1.000 | PASS |
| `clean_test` | `adversarial_hardened` | 100.0% (100.0–100.0%) | 0.0% (0.0–0.0%) | 1.000 | 0.010 | 1.000 | PASS |
| `drift_test` | `baseline` | 100.0% (100.0–100.0%) | **95.0%** (91.0–99.0%) | 1.000 | 0.386 | 0.678 | **FAIL** |
| `drift_test` | `adversarial_hardened` | 100.0% (100.0–100.0%) | **3.0%** (0.0–7.0%) | 1.000 | 0.116 | 0.985 | **PASS** |
| `adversarial_evasion` | `baseline` | **87.0%** (80.0–93.0%) | 0.0% (0.0–0.0%) | 1.000 | 0.099 | 0.930 | **FAIL** |
| `adversarial_evasion` | `adversarial_hardened` | **100.0%** (100.0–100.0%) | 0.0% (0.0–0.0%) | 1.000 | 0.012 | 1.000 | **PASS** |

### Paired Significance (`adversarial_hardened` vs. `baseline`) & Covariate Drift

- **`drift_test`:** Baseline accuracy drops to `52.5%` due to a `95.0%` false-positive spike on longer SaaS query URLs (`url_length` PSI = `7.440`, `query_length` PSI = `16.542`, KS `p = 1.42e-89`), whereas `adversarial_hardened` reaches `98.5%` accuracy (McNemar $\chi^2 = 90.01$, **`p = 2.37e-21`**).
- **`adversarial_evasion`:** Baseline recall drops to `87.0%` under Cyrillic homoglyphs, subdomain padding, and leetspeak/percent-encoding, whereas `adversarial_hardened` achieves `100.0%` recall and `0.0%` FPR (McNemar $\chi^2 = 11.08$, **`p = 2.44e-04`**).

---

## Quick Start

```powershell
# Run pytest suite (8 tests)
python -m pytest -v

# Run full evaluation & enforce deployment gate
$env:PYTHONPATH="src"
python -m sec_ml_drift.cli run --min-recall 0.90 --max-fpr 0.05 --min-auc 0.92 --enforce-hardened-gate

# Start FastAPI scoring & benchmark service
uvicorn sec_ml_drift.api:app --reload
```

### API Endpoints
- `GET /health` — Health check
- `POST /predict` — Score URLs with `baseline` or `adversarial_hardened`
- `POST /benchmark` — Run full clean/drift/evasion evaluation and return JSON metrics
