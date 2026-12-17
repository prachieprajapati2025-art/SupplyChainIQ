"""Unit tests for Pydantic environment configuration."""

from pathlib import Path

from src.utils.config import Settings, get_settings


def test_settings_defaults_to_sqlite(monkeypatch) -> None:
    """Default configuration targets local SQLite without requiring .env."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(_env_file=None)

    assert settings.app_name == "SupplyChainIQ"
    assert settings.is_sqlite is True
    assert settings.is_postgresql is False
    assert settings.database_url.startswith("sqlite:///")
    assert settings.random_seed == 42


def test_settings_accepts_postgresql_url(monkeypatch) -> None:
    """Switching DATABASE_URL to PostgreSQL flips backend flags cleanly."""
    pg_url = "postgresql+psycopg://user:pass@localhost:5432/supplychainiq"
    monkeypatch.setenv("DATABASE_URL", pg_url)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.database_url == pg_url
    assert settings.is_postgresql is True
    assert settings.is_sqlite is False
    assert settings.app_env == "production"
    assert settings.api_port == 9000


def test_get_settings_returns_cached_instance() -> None:
    """get_settings() caches the Settings singleton cleanly."""
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second


def test_env_example_exists_and_documents_database_url() -> None:
    """Verify .env.example exists and includes DATABASE_URL template."""
    env_example = Path(__file__).resolve().parent.parent / ".env.example"
    assert env_example.is_file()
    content = env_example.read_text(encoding="utf-8")
    assert "DATABASE_URL=" in content
    assert "postgresql" in content
