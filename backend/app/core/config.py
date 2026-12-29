"""Centralized application configuration via pydantic-settings.

Settings are loaded from environment variables (and an optional ``.env`` file).
API keys are stored as :class:`~pydantic.SecretStr`, so they are masked in logs
and ``repr`` output and are never serialized into API responses.
"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings.

    Attributes:
        openai_api_key: Optional OpenAI API key (masked).
        gemini_api_key: Optional Gemini API key (masked).
        groq_api_key: Optional Groq API key (masked).
        default_llm_provider: Provider name used when none is specified.
        default_temperature: Default sampling temperature.
        default_max_tokens: Default maximum output tokens.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Secrets: never logged or exposed. Default to None when unset.
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    # Non-secret LLM defaults.
    default_llm_provider: str = "mock"
    default_temperature: float = 0.7
    default_max_tokens: int = 512

    # Per-provider default model names (override via *_MODEL env vars).
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-1.5-flash"
    groq_model: str = "llama-3.1-8b-instant"

    # Request timeout (seconds) applied to real provider SDK calls.
    llm_timeout_seconds: float = 30.0

    # Routing configuration. Keyword routing is the default for backward
    # compatibility; llm/hybrid use the configured provider and (optional) model.
    routing_strategy: str = "keyword"
    routing_provider: str = "mock"
    routing_model: str | None = None

    # Cross-provider LLM fallback. Disabled by default. When enabled, the
    # ordered chain (comma-separated provider names) is used instead of the
    # single routing provider. Each provider uses its own configured model.
    llm_fallback_enabled: bool = False
    llm_fallback_chain: str = ""
    llm_fallback_max_attempts_per_provider: int = 1
    llm_fallback_backoff_base_seconds: float = 0.2
    llm_fallback_overall_timeout_seconds: float = 30.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
