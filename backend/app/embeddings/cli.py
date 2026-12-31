"""CLI to download and smoke-test the real embedding model.

Run:
    python -m app.embeddings --download   # fetch the model once, then test it
    python -m app.embeddings              # test the locally cached model
"""

import argparse
import asyncio

from app.core.config import Settings
from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.exceptions import EmbeddingError
from app.embeddings.providers.sentence_transformer import SentenceTransformerProvider
from app.embeddings.vectors import cosine_similarity

_QUERY = "How do I reset my password?"
_RELATED = "Steps to recover access to your account after forgetting credentials."
_UNRELATED = "The recipe calls for two cups of flour and a pinch of salt."


async def check_model(provider: BaseEmbeddingProvider) -> bool:
    """Embed three sample sentences and report whether ranking is sensible."""
    info = await provider.info()
    query, related, unrelated = await provider.embed([_QUERY, _RELATED, _UNRELATED])
    related_score = cosine_similarity(query, related)
    unrelated_score = cosine_similarity(query, unrelated)
    print(f"model={provider.model}")
    print(f"dimension={info.dimension} max_tokens={info.max_tokens}")
    print(f"similarity related={related_score:.3f} unrelated={unrelated_score:.3f}")
    ok = related_score > unrelated_score
    print(f"status={'OK' if ok else 'FAILED'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="embedding-check", description="Check the embedding model."
    )
    parser.add_argument("--model", default=None, help="defaults to EMBEDDING_MODEL")
    parser.add_argument(
        "--download",
        action="store_true",
        help="allow downloading the model from Hugging Face",
    )
    args = parser.parse_args(argv)

    settings = Settings()
    provider = SentenceTransformerProvider(
        model=args.model or settings.embedding_model,
        device=settings.embedding_device,
        allow_download=args.download,
    )
    try:
        return 0 if asyncio.run(check_model(provider)) else 1
    except EmbeddingError as exc:
        print(f"status=FAILED\nerror={exc}")
        return 1
