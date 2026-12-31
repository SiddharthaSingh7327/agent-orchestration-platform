"""Retrieval service: embeds chunks for indexing and answers searches."""

import asyncio
from collections.abc import Sequence

import numpy as np

from app.documents.schemas import DocumentChunk
from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.exceptions import InvalidEmbeddingInputError
from app.embeddings.vectors import norms
from app.retrieval.schemas import RetrievalRequest, RetrievalResponse, RetrievedChunk
from app.retrieval.vector_store import DocumentVectors, InMemoryVectorStore


class RetrievalService:
    """Connects an embedding provider to a vector store."""

    def __init__(
        self,
        provider: BaseEmbeddingProvider,
        store: InMemoryVectorStore,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> None:
        self.provider = provider
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    async def prepare(
        self, document_id: str, chunks: Sequence[DocumentChunk]
    ) -> DocumentVectors:
        """Embed all chunks of a document without modifying the store.

        Chunks over the model's token limit are split into segments, each
        embedded separately and linked back to the original chunk. Segments
        that embed to a zero vector carry no signal and are skipped.
        """
        self.store.check_capacity(len(chunks))
        info = await self.provider.info()
        split = await self.provider.split_to_fit([c.text for c in chunks])
        owners = [i for i, segments in enumerate(split) for _ in segments]
        segments = [s for group in split for s in group]
        self.store.check_capacity(len(segments))

        vectors = await self.provider.embed(segments)
        usable = norms(vectors) > 0
        return DocumentVectors.build(
            document_id,
            chunks,
            np.asarray(owners, dtype=np.intp)[usable].tolist(),
            vectors[usable],
            info.dimension,
        )

    async def search(self, request: RetrievalRequest) -> RetrievalResponse:
        """Embed the query and return the most similar chunks."""
        top_k = request.top_k or self.top_k
        min_score = self.min_score if request.min_score is None else request.min_score

        info = await self.provider.info()
        (tokens,) = await self.provider.count_tokens([request.query])
        if tokens > info.max_tokens:
            raise InvalidEmbeddingInputError(
                f"The query exceeds the embedding model limit of "
                f"{info.max_tokens} tokens."
            )
        (vector,) = await self.provider.embed([request.query])
        hits = await asyncio.to_thread(
            self.store.search, vector, top_k, min_score, request.document_ids
        )
        return RetrievalResponse(
            provider=self.provider.name,
            model=self.provider.model,
            top_k=top_k,
            min_score=min_score,
            results=[
                RetrievedChunk(
                    rank=rank,
                    chunk_id=hit.chunk.id,
                    score=round(hit.score, 6),
                    text=hit.chunk.text,
                    metadata=hit.chunk.metadata,
                )
                for rank, hit in enumerate(hits, start=1)
            ],
        )
