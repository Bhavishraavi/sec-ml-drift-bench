"""NumPy L2-regularized Logistic Regression threat classifier with z-score standardization."""

from __future__ import annotations

import numpy as np

from sec_ml_drift.features import vectorize_urls
from sec_ml_drift.perturbations import generate_adversarial_split
from sec_ml_drift.schemas import URLSample


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class ThreatClassifier:
    """Binary malicious-URL classifier supporting clean or adversarial-augmented training."""

    def __init__(
        self,
        name: str,
        hardened: bool = False,
        l2_reg: float = 0.015,
        lr: float = 0.25,
        epochs: int = 450,
    ) -> None:
        self.name = name
        self.hardened = hardened
        self.l2_reg = l2_reg
        self.lr = lr
        self.epochs = epochs
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._bias: float = 0.0

    def fit(self, samples: list[URLSample], augment_adversarial: bool = False) -> ThreatClassifier:
        """Train classifier with optional adversarial evasion data augmentation."""
        train_items = list(samples)
        if augment_adversarial:
            # Keep 50/50 class balance during adversarial augmentation so probabilities stay calibrated
            adv_items = generate_adversarial_split(samples, seed=999)
            train_items.extend(adv_items)

        urls = [s.url for s in train_items]
        y = np.array([s.label for s in train_items], dtype=np.float64)
        x_raw = vectorize_urls(urls, hardened=self.hardened)

        self._mean = x_raw.mean(axis=0)
        self._std = np.where(x_raw.std(axis=0) > 1e-8, x_raw.std(axis=0), 1.0)
        x = (x_raw - self._mean) / self._std

        n_samples, n_features = x.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0

        for _ in range(self.epochs):
            preds = _sigmoid(x @ w + b)
            err = preds - y
            grad_w = (x.T @ err) / n_samples + self.l2_reg * w
            grad_b = float(err.mean())
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self._weights = w
        self._bias = b
        return self

    def predict_proba(self, urls: list[str]) -> np.ndarray:
        """Return calibrated probabilities of label=1 (malicious)."""
        if self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError("Classifier must be fitted before calling predict_proba.")
        x_raw = vectorize_urls(urls, hardened=self.hardened)
        x = (x_raw - self._mean) / self._std
        return _sigmoid(x @ self._weights + self._bias)

    def predict(self, urls: list[str], threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions at the given probability threshold."""
        return (self.predict_proba(urls) >= threshold).astype(int)
