"""CLI for live provider smoke tests.

Verifies a single provider (Gemini or Groq) with one small real request. Real
calls require the explicit ``--live`` flag; without it the CLI performs a
credential/model dry run and makes no network request.

Run:
    python -m app.diagnostics --provider gemini          # dry run (no API call)
    python -m app.diagnostics --provider gemini --live   # one real request
"""

import argparse
import asyncio

from app.core.config import Settings
from app.core.container import build_llm_registry
from app.diagnostics.smoke import (
    SUPPORTED_PROVIDERS,
    DiagnosticResult,
    SmokeResult,
    credential_status,
    diagnose_provider,
    run_smoke_test,
)
from app.llm.registry import ProviderNotFoundError


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="provider-smoke-test",
        description=(
            "Live smoke test for a single LLM provider (one small request). "
            "Cross-provider fallback is disabled; providers are verified in "
            "isolation."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        required=True,
        help="which provider to verify (tested independently)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="make one real API request (required for any network call)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="optional model override; defaults to the configured model",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="optional probe query override",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help=(
            "verbose mode: show the raw classification response, finish reason, "
            "and token usage (incl. reasoning tokens) for the probe query"
        ),
    )
    return parser.parse_args(argv)


def _print_credentials(settings: Settings) -> None:
    """Print the load status of all supported credentials (never the values)."""
    print("Credential status (values never shown):")
    for name in SUPPORTED_PROVIDERS:
        status = credential_status(settings, name)
        mark = "loaded" if status.configured else "MISSING"
        print(f"  {name:<7} key={mark:<8} model={status.model}")


def _print_diagnostic(result: DiagnosticResult) -> None:
    print(f"\n=== Diagnostic: {result.provider} (LIVE) ===")
    print(f"model={result.model}")
    if result.error:
        print("status=FAILED")
        print(f"error={result.error}")
        return
    print(f"finish_reason={result.finish_reason}")
    print(f"classification={result.classification} (valid={result.classification_valid})")
    print(
        "tokens: "
        f"input={result.input_tokens} output={result.output_tokens} "
        f"total={result.total_tokens} reasoning={result.reasoning_tokens}"
    )
    print(f"raw_response_text={result.raw_response_text!r}")
    if result.finish_reason == "length" and not result.classification_valid:
        print(
            "hint: finish_reason='length' with empty/invalid content indicates "
            "the token budget was exhausted (likely by reasoning tokens)."
        )


def _print_result(result: SmokeResult) -> None:
    print(f"\n=== Smoke test: {result.provider} (LIVE) ===")
    print(f"model={result.model}")
    if result.ok:
        print("status=OK")
        print(
            f"classification={result.classification} "
            f"(valid={result.classification_valid})"
        )
        print(f"latency_ms={result.latency_ms}")
        print(
            "tokens: "
            f"input={result.input_tokens} output={result.output_tokens} "
            f"total={result.total_tokens}"
        )
    else:
        print("status=FAILED")
        print(f"classification_valid={result.classification_valid}")
        print(f"error={result.error}")


def run(args: argparse.Namespace) -> SmokeResult | DiagnosticResult | None:
    """Verify credentials and, when ``--live`` is set, run one smoke test."""
    settings = Settings()
    _print_credentials(settings)

    status = credential_status(settings, args.provider)
    if not status.configured:
        print(
            f"\n{args.provider}: API key is missing or empty; cannot run a smoke "
            f"test. Set a non-empty {args.provider.upper()}_API_KEY in your local "
            f".env, then re-run with --live."
        )
        return None

    if not args.live:
        print(
            f"\n{args.provider}: dry run only (no API call made). "
            f"Re-run with --live to send one small request to '{status.model}'."
        )
        return None

    # Build the registry from settings and resolve the single provider directly.
    # We intentionally bypass the routing factory / fallback chain so this
    # provider is verified in complete isolation.
    registry = build_llm_registry(settings)
    try:
        provider = registry.get(args.provider)
    except ProviderNotFoundError:
        print(f"\n{args.provider}: provider is not registered; check the API key.")
        return None

    kwargs = {"model": args.model}
    if args.query:
        kwargs["query"] = args.query

    if args.diagnose:
        diagnostic = asyncio.run(diagnose_provider(provider, **kwargs))
        _print_diagnostic(diagnostic)
        return diagnostic

    result = asyncio.run(run_smoke_test(provider, **kwargs))
    _print_result(result)
    return result


def main(argv: list[str] | None = None) -> SmokeResult | DiagnosticResult | None:
    """CLI entry point."""
    return run(_parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    main()
