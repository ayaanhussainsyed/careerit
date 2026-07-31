"""Config guards.

The production guard is the only thing standing between a copied `.env.example`
and a deployment whose session cookies anyone can forge, so it gets tests.
"""
import secrets

import pytest

from config import (
    ConfigError,
    DevelopmentConfig,
    ProductionConfig,
    TestingConfig,
    get_config,
)

REAL_SECRET = secrets.token_hex(32)


def _production(monkeypatch, secret, url="https://x.supabase.co", key="anon-key"):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", secret, raising=False)
    monkeypatch.setattr(ProductionConfig, "SUPABASE_URL", url, raising=False)
    monkeypatch.setattr(ProductionConfig, "SUPABASE_ANON_KEY", key, raising=False)
    return ProductionConfig


@pytest.mark.parametrize(
    "weak",
    [
        "",
        "change-me",            # the value shipped in .env.example
        "dev-insecure",         # the dev fallback
        "a" * 31,               # one char under the floor
    ],
)
def test_production_refuses_weak_secret(monkeypatch, weak):
    cfg = _production(monkeypatch, weak)
    with pytest.raises(ConfigError, match="SECRET_KEY"):
        cfg.validate()


def test_production_accepts_generated_secret(monkeypatch):
    _production(monkeypatch, REAL_SECRET).validate()  # must not raise


def test_env_example_placeholder_is_rejected(monkeypatch):
    """Whatever `.env.example` ships must not be able to boot production.

    Guards against the file and the check drifting apart — the previous
    implementation compared against a hardcoded string, so editing one without
    the other silently disabled the check.
    """
    from pathlib import Path

    text = Path(__file__).resolve().parent.parent.joinpath(".env.example").read_text()
    shipped = next(
        line.split("=", 1)[1].strip()
        for line in text.splitlines()
        if line.startswith("SECRET_KEY=")
    )
    cfg = _production(monkeypatch, shipped)
    with pytest.raises(ConfigError, match="SECRET_KEY"):
        cfg.validate()


@pytest.mark.parametrize("missing", ["SUPABASE_URL", "SUPABASE_ANON_KEY"])
def test_production_requires_supabase_config(monkeypatch, missing):
    cfg = _production(monkeypatch, REAL_SECRET)
    monkeypatch.setattr(cfg, missing, "", raising=False)
    with pytest.raises(ConfigError, match=missing):
        cfg.validate()


def test_development_and_testing_tolerate_anything():
    DevelopmentConfig.validate()
    TestingConfig.validate()


def test_get_config_resolves_names_and_falls_back():
    assert get_config("production") is ProductionConfig
    assert get_config("testing") is TestingConfig
    assert get_config("development") is DevelopmentConfig
    assert get_config("nonsense") is DevelopmentConfig
