"""Application container: builds and wires the orchestration components.

This module assembles the registry (with the three mock agents registered),
the keyword router, and the orchestrator. It exposes lightweight accessors used
as FastAPI dependencies so the same singletons are reused across requests.
"""

from functools import lru_cache

from app.agents.rag_agent import RAGAgent
from app.agents.registry import AgentRegistry
from app.agents.search_agent import SearchAgent
from app.agents.sql_agent import SQLAgent
from app.core.config import Settings, get_settings, has_credential
from app.documents.chunking import ChunkingConfig
from app.documents.repository import InMemoryDocumentRepository
from app.documents.service import DocumentService, IngestionLimits
from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.providers.mock import (
    MOCK_EMBEDDING_PROVIDER,
    MockEmbeddingProvider,
)
from app.embeddings.providers.sentence_transformer import SentenceTransformerProvider
from app.llm.providers.gemini_provider import GeminiProvider
from app.llm.providers.groq_provider import GroqProvider
from app.llm.providers.mock import MockLLMProvider
from app.llm.providers.openai_provider import OpenAIProvider
from app.llm.registry import LLMProviderRegistry
from app.retrieval.service import RetrievalService
from app.retrieval.vector_store import InMemoryVectorStore
from app.services.orchestrator import Orchestrator
from app.services.routing.factory import build_router


def build_registry() -> AgentRegistry:
    """Create a registry with all built-in mock agents registered."""
    registry = AgentRegistry()
    registry.register(RAGAgent())
    registry.register(SQLAgent())
    registry.register(SearchAgent())
    return registry


def build_llm_registry(settings: Settings | None = None) -> LLMProviderRegistry:
    """Create an LLM provider registry.

    The offline mock provider is always registered. Each real provider is
    registered only when its corresponding API key is configured, so the
    application runs fine with no credentials at all.
    """
    settings = settings or get_settings()
    registry = LLMProviderRegistry()
    registry.register(MockLLMProvider())

    # A provider is registered only when its key is present AND non-empty, so a
    # blank value in .env does not create a half-configured provider. This uses
    # the same check as the credential diagnostic to keep the two consistent.
    if has_credential(settings.openai_api_key):
        registry.register(
            OpenAIProvider(
                api_key=settings.openai_api_key,
                default_model=settings.openai_model,
                timeout=settings.llm_timeout_seconds,
            )
        )
    if has_credential(settings.gemini_api_key):
        registry.register(
            GeminiProvider(
                api_key=settings.gemini_api_key,
                default_model=settings.gemini_model,
                timeout=settings.llm_timeout_seconds,
            )
        )
    if has_credential(settings.groq_api_key):
        registry.register(
            GroqProvider(
                api_key=settings.groq_api_key,
                default_model=settings.groq_model,
                timeout=settings.llm_timeout_seconds,
            )
        )
    return registry


@lru_cache(maxsize=1)
def get_registry() -> AgentRegistry:
    """Return the process-wide agent registry singleton."""
    return build_registry()


@lru_cache(maxsize=1)
def get_llm_registry() -> LLMProviderRegistry:
    """Return the process-wide LLM provider registry singleton."""
    return build_llm_registry()


def build_orchestrator(settings: Settings | None = None) -> Orchestrator:
    """Build an orchestrator wired with the configured routing strategy."""
    settings = settings or get_settings()
    router = build_router(settings, get_llm_registry())
    return Orchestrator(registry=get_registry(), router=router)


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    """Return the process-wide orchestrator singleton."""
    return build_orchestrator()


def build_embedding_provider(
    settings: Settings | None = None,
) -> BaseEmbeddingProvider:
    """Create the configured embedding provider. No model is loaded here."""
    settings = settings or get_settings()
    if settings.embedding_provider == MOCK_EMBEDDING_PROVIDER:
        return MockEmbeddingProvider(batch_size=settings.embedding_batch_size)
    return SentenceTransformerProvider(
        model=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
        allow_download=settings.embedding_allow_download,
    )


def build_document_service(settings: Settings | None = None) -> DocumentService:
    """Build a document service with fresh in-memory storage and retrieval."""
    settings = settings or get_settings()
    vector_store = InMemoryVectorStore(max_vectors=settings.vector_store_max_vectors)
    return DocumentService(
        repository=InMemoryDocumentRepository(
            max_documents=settings.document_max_stored_documents,
            max_stored_chars=settings.document_max_stored_chars,
            vector_store=vector_store,
        ),
        retrieval=RetrievalService(
            provider=build_embedding_provider(settings),
            store=vector_store,
            top_k=settings.retrieval_top_k,
            min_score=settings.retrieval_min_score,
        ),
        chunking=ChunkingConfig(
            chunk_size=settings.document_chunk_size,
            chunk_overlap=settings.document_chunk_overlap,
        ),
        limits=IngestionLimits(
            max_upload_bytes=settings.document_max_upload_bytes,
            max_pages=settings.document_max_pages,
            max_text_chars=settings.document_max_text_chars,
            max_chunks=settings.document_max_chunks,
        ),
    )


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    """Return the process-wide document service singleton."""
    return build_document_service()
