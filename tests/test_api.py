"""API tests for FastAPI threat classifier and drift/robustness benchmark endpoints."""

from fastapi.testclient import TestClient

from sec_ml_drift.api import app

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_distinguishes_benign_vs_homoglyph_phishing() -> None:
    resp = client.post(
        "/predict",
        json={
            "model_type": "adversarial_hardened",
            "urls": [
                "https://docs.python.org/3/library/pathlib.html",
                "http://\u043ekt\u0430-l\u043eg\u0456n-412.tk/auth/verify?token=991122",
            ],
        },
    )
    assert resp.status_code == 200
    items = resp.json()
    assert items[0]["predicted_label"] == 0
    assert items[1]["predicted_label"] == 1
    assert items[1]["malicious_probability"] > 0.7


def test_benchmark_endpoint() -> None:
    resp = client.post("/benchmark")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["metrics"]) == 6
    assert len(data["drift_reports"]) == 2
    assert len(data["significance_tests"]) == 3
