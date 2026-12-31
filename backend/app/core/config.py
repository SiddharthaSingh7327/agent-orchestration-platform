"""Centralized application configuration via pydantic-settings.

Settings are loaded from environment variables (and an optional ``.env`` file).
API keys are stored as :class:`~pydantic.SecretStr`, so they are masked in logs
and ``repr`` output and are never serialized into API responses.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve ``.env`` by absolute path so it loads regardless of the current
# working directory (the backend is typically run from ``backend/`` while the
# ``.env`` lives at the repository root, next to ``.env.example``).
_CORE_DIR = Path(__file__).resolve().parent  # backend/app/core
_BACKEND_DIR = _CORE_DIR.parents[1]  # backend
_REPO_ROOT = _CORE_DIR.parents[2]  # repository root

# A backend-local .env (if present) overrides the repo-root one.
_ENV_FILES = (str(_REPO_ROOT / ".env"), str(_BACKEND_DIR / ".env"))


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
        env_file=_ENV_FILES,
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
    # Verified against current provider docs (Dec 2026): the former defaults
    # gemini-1.5-flash and llama-3.1-8b-instant have been retired upstream.
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-20b"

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

    # Document ingestion. Chunk size and overlap are measured in characters.
    # Overlap < size is checked by ChunkingConfig: a model-level validator here
    # would echo raw input values, including API keys, in its error message.
    document_max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    document_max_pages: int = Field(default=500, gt=0)
    document_max_text_chars: int = Field(default=10_000_000, gt=0)
    document_max_chunks: int = Field(default=20_000, gt=0)
    document_chunk_size: int = Field(default=1000, gt=0)
    document_chunk_overlap: int = Field(default=200, ge=0)

    # Total in-memory storage limits across all documents.
    document_max_stored_documents: int = Field(default=100, gt=0)
    document_max_stored_chars: int = Field(default=50_000_000, gt=0)
    vector_store_max_vectors: int = Field(default=50_000, gt=0)

    # Embeddings. The model loads lazily from the local cache unless downloads
    # are explicitly allowed.
    embedding_provider: Literal["sentence-transformers", "mock"] = (
        "sentence-transformers"
    )
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_device: str | None = None
    embedding_allow_download: bool = False

    # Retrieval defaults.
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_min_score: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("retrieval_min_score", "embedding_device", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


def has_credential(secret: SecretStr | None) -> bool:
    """Return whether an API-key secret is actually usable.

    A key counts as configured only when it is present **and** non-empty after
    stripping surrounding whitespace. A blank value (e.g. ``GROQ_API_KEY=`` in
    ``.env``) is *not* configured, even though it parses to a non-``None``
    :class:`~pydantic.SecretStr`. The secret value itself is never logged or
    returned — only this boolean.
    """
    return secret is not None and bool(secret.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
