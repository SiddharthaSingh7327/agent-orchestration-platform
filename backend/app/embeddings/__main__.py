"""Allow running the embedding check via ``python -m app.embeddings``."""

from app.embeddings.cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
