"""Deterministic synthetic benign/phishing URL dataset generator with clean and drifted splits."""

from __future__ import annotations

import random

from sec_ml_drift.schemas import URLSample

BENIGN_DOMAINS = (
    "github.com",
    "docs.python.org",
    "aws.amazon.com",
    "developer.mozilla.org",
    "kubernetes.io",
    "cloud.google.com",
    "pypi.org",
    "fastapi.tiangolo.com",
    "numpy.org",
    "arxiv.org",
)

BENIGN_PATHS = (
    "docs/getting-started",
    "api/v2/status",
    "blog/release-notes",
    "guides/authentication",
    "reference/configuration",
    "projects/overview",
    "security/advisories",
    "packages/latest",
)

PHISH_BRANDS = ("okta", "microsoft", "aws", "github", "paypal", "chase", "dropbox", "slack")
PHISH_ACTIONS = ("login", "verify", "secure", "update", "signin", "account", "unlock", "billing")
PHISH_TLDS_CLEAN = ("tk", "ml", "xyz", "top", "click")
PHISH_TLDS_DRIFT = ("cfd", "sbs", "zip", "mov", "quest")


def generate_dataset(
    n_train: int = 500,
    n_clean_test: int = 200,
    n_drift_test: int = 200,
    seed: int = 42,
) -> tuple[list[URLSample], list[URLSample], list[URLSample]]:
    """Generate deterministic train, clean test, and drifted test URL datasets."""
    rng = random.Random(seed)

    def _make_benign(idx: int, split: str, drifted: bool) -> URLSample:
        dom = rng.choice(BENIGN_DOMAINS)
        path = rng.choice(BENIGN_PATHS)
        sub = rng.choice(["", "www.", "docs.", "api."])
        if drifted:
            # Enterprise SaaS query-string drift: longer paths, session/UTM params, numbers
            token = f"sess_{rng.randint(10000, 99999)}"
            sub = rng.choice(["cdn-us-west.", "static-assets.", "portal-v2.", "auth-docs."])
            url = f"https://{sub}{dom}/{path}/v{rng.randint(2, 9)}/{token}?utm_source=portal&tab=overview&page={rng.randint(1, 20)}"
        else:
            url = f"https://{sub}{dom}/{path}/{rng.randint(1, 99)}"
        return URLSample(sample_id=f"{split}-b-{idx:04d}", url=url, label=0, split=split)

    def _make_phish(idx: int, split: str, drifted: bool) -> URLSample:
        brand = rng.choice(PHISH_BRANDS)
        action = rng.choice(PHISH_ACTIONS)
        if drifted:
            # Emerging phishing patterns: new TLDs, OAuth/SSO redirect lures, deeper subdomains
            tld = rng.choice(PHISH_TLDS_DRIFT)
            host = f"{brand}-sso-{action}.auth-portal-{rng.randint(10, 99)}.{tld}"
            url = f"http://{host}/oauth2/authorize?client_id={brand}&redirect=verify-{rng.randint(100, 999)}&next=/confirm"
        else:
            tld = rng.choice(PHISH_TLDS_CLEAN)
            sep = rng.choice(["-", "."])
            if rng.random() < 0.25:
                ip = f"{rng.randint(45, 210)}.{rng.randint(10, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
                url = f"http://{ip}/{brand}/{action}-session-{rng.randint(100, 999)}.html"
            else:
                host = f"{brand}{sep}{action}-{rng.randint(10, 999)}.{tld}"
                url = f"http://{host}/auth/{action}?token={rng.randint(100000, 999999)}"
        return URLSample(sample_id=f"{split}-p-{idx:04d}", url=url, label=1, split=split)

    def _build_split(n: int, split: str, drifted: bool) -> list[URLSample]:
        half = n // 2
        items = [_make_benign(i, split, drifted) for i in range(half)] + [
            _make_phish(i, split, drifted) for i in range(n - half)
        ]
        rng.shuffle(items)
        return items

    return (
        _build_split(n_train, "train", drifted=False),
        _build_split(n_clean_test, "clean_test", drifted=False),
        _build_split(n_drift_test, "drift_test", drifted=True),
    )
