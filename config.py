"""Application configuration.

Twelve-factor style: every setting comes from an environment variable (loaded
from `.env` during development via python-dotenv). Pick a config with the
FLASK_CONFIG env var; `get_config()` resolves it.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# Dev-only fallback so the app boots without a `.env`. Deliberately far too
# short to clear the production floor below — that's what makes it safe.
_DEV_SECRET = "devwhyru"

# Minimum length for a production signing key. `secrets.token_hex(32)` yields 64
# characters; anything short enough to have been typed by hand is a placeholder.
# Checking length rather than matching a known string means the guard cannot
# silently rot when `.env.example` and this file drift apart.
_MIN_SECRET_LEN = 32


class ConfigError(RuntimeError):
    """Raised when the environment is misconfigured badly enough to refuse boot."""


class BaseConfig:
    # --- Flask ---
    SECRET_KEY = os.environ.get("SECRET_KEY", _DEV_SECRET)

    # --- Supabase (Auth + REST) ---
    SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
    SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY", "")
    # Backend-only, bypasses row-level security. Never send to the browser.
    SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

    # --- Postgres (the knowledge graph; unused by auth) ---
    DATABASE_URL = os.environ.get("DATABASE_URL", "")

    # --- Session cookie hardening ---
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 24 * 7  # 7 days

    @classmethod
    def validate(cls) -> None:
        """Hook for per-environment sanity checks. Dev tolerates anything."""


class DevelopmentConfig(BaseConfig):
    DEBUG = True


class TestingConfig(BaseConfig):
    TESTING = True
    DEBUG = False
    SECRET_KEY = "testing-only"
    WTF_CSRF_ENABLED = False


class ProductionConfig(BaseConfig):
    DEBUG = False
    SESSION_COOKIE_SECURE = True  # HTTPS only

    @classmethod
    def validate(cls) -> None:
        # A guessable signing key means anyone can forge a session cookie.
        # Failing to boot is the correct response — a warning gets scrolled past.
        if len(cls.SECRET_KEY or "") < _MIN_SECRET_LEN:
            raise ConfigError(
                f"SECRET_KEY must be at least {_MIN_SECRET_LEN} characters; got "
                f"{len(cls.SECRET_KEY or '')}. This is still a placeholder. "
                "Generate a real one with: "
                'python -c "import secrets; print(secrets.token_hex(32))"'
            )
        missing = [
            name
            for name in ("SUPABASE_URL", "SUPABASE_ANON_KEY")
            if not getattr(cls, name)
        ]
        if missing:
            raise ConfigError(
                f"Missing required production config: {', '.join(missing)}."
            )


_CONFIGS = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(name: str | None = None):
    """Return the config class for `name` (or the FLASK_CONFIG env var)."""
    name = name or os.environ.get("FLASK_CONFIG", "development")
    return _CONFIGS.get(name, DevelopmentConfig)
