"""Adversarial URL evasion perturbations for testing threat-detection robustness."""

from __future__ import annotations

import random
from urllib.parse import urlparse, urlunparse

from sec_ml_drift.schemas import URLSample

HOMOGLYPH_MAP = str.maketrans({
    "a": "\u0430",  # Cyrillic a
    "e": "\u0435",  # Cyrillic ie
    "i": "\u0456",  # Cyrillic i
    "o": "\u043e",  # Cyrillic o
    "p": "\u0440",  # Cyrillic er
    "c": "\u0441",  # Cyrillic es
})

LEET_EVASION_MAP = str.maketrans({
    "o": "0",
    "i": "1",
    "e": "3",
    "a": "4",
    "s": "5",
})

PADDING_SUBDOMAINS = (
    "cdn-static.docs.assets",
    "portal-media.help.support",
    "static-assets.kb.cloud",
)


def perturb_homoglyph(url: str) -> str:
    """Replace Latin letters with Cyrillic homoglyphs, use .com TLD, and upgrade to https."""
    parsed = urlparse(url)
    host_base = parsed.netloc.rsplit(".", 1)[0]
    host = f"{host_base}.com".translate(HOMOGLYPH_MAP)
    path = parsed.path.translate(HOMOGLYPH_MAP)
    return urlunparse(parsed._replace(scheme="https", netloc=host, path=path))


def perturb_subdomain_padding(url: str, rng: random.Random) -> str:
    """Prepend benign-looking subdomains, mask TLD as .net, and dilute with doc path + params."""
    parsed = urlparse(url)
    pad = rng.choice(PADDING_SUBDOMAINS)
    host_base = parsed.netloc.rsplit(".", 1)[0].translate(LEET_EVASION_MAP)
    new_host = f"{pad}.{host_base}.cloud-portal.net"
    sep = "&" if parsed.query else ""
    new_query = f"{parsed.query}{sep}utm_source=newsletter&ref=docs_portal&v=2"
    return urlunparse(parsed._replace(scheme="https", netloc=new_host, path="/docs/reference/session", query=new_query))


def perturb_leet_and_encoding(url: str) -> str:
    """Obfuscate keywords with leetspeak + percent-encoding on .org/.com and upgrade to https."""
    parsed = urlparse(url)
    host_base = parsed.netloc.rsplit(".", 1)[0].translate(LEET_EVASION_MAP)
    new_host = f"{host_base}.org"
    new_path = parsed.path.translate(LEET_EVASION_MAP).replace("/", "/%2e/")
    return urlunparse(parsed._replace(scheme="https", netloc=new_host, path=new_path))


def generate_adversarial_split(
    samples: list[URLSample],
    seed: int = 123,
) -> list[URLSample]:
    """Create an adversarial evasion test split preserving benign samples and perturbing malicious ones."""
    rng = random.Random(seed)
    adv_samples: list[URLSample] = []

    for idx, sample in enumerate(samples):
        if sample.label == 0:
            adv_samples.append(sample.model_copy(update={"split": "adversarial_evasion"}))
            continue

        mode = idx % 3
        if mode == 0:
            adv_url = perturb_homoglyph(sample.url)
            atk = "homoglyph_domain"
        elif mode == 1:
            adv_url = perturb_subdomain_padding(sample.url, rng)
            atk = "subdomain_padding"
        else:
            adv_url = perturb_leet_and_encoding(sample.url)
            atk = "leet_percent_obfuscation"

        adv_samples.append(
            URLSample(
                sample_id=f"adv-{sample.sample_id}",
                url=adv_url,
                label=1,
                split="adversarial_evasion",
                attack_type=atk,
            )
        )

    return adv_samples
