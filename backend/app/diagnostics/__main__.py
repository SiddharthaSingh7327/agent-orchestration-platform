"""Allow running the smoke test via ``python -m app.diagnostics``."""

from app.diagnostics.cli import main

if __name__ == "__main__":  # pragma: no cover
    main()
