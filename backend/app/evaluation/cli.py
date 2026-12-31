"""Command-line interface for the routing benchmark.

Defaults to **offline** execution using the deterministic mock provider. Real
API calls require the explicit ``--live`` flag (and configured keys). Keyword
routing needs no provider and is fully offline.
"""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.core.container import build_llm_registry
from app.evaluation.benchmark import run_benchmark
from app.evaluation.dataset import (
    DATASET_VERSION,
    load_split,
    sample_distribution,
    stratified_sample,
)
from app.evaluation.outputs import write_metrics_json, write_results_csv
from app.evaluation.plots import generate_plots
from app.evaluation.schemas import BenchmarkConfig, BenchmarkReport
from app.llm.providers.groq_provider import REASONING_EFFORT, GroqProvider
from app.llm.registry import ProviderNotFoundError
from app.services.routing.factory import build_router
from app.services.routing.llm import ROUTING_MAX_TOKENS, ROUTING_TEMPERATURE


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="routing-benchmark",
        description="Benchmark routing strategies against the synthetic dataset.",
    )
    parser.add_argument(
        "--strategy", choices=["keyword", "llm", "hybrid"], default="keyword"
    )
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument(
        "--sample-size", type=int, default=0, help="0 means the full split"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--live",
        action="store_true",
        help="allow real API calls (otherwise the offline mock is used)",
    )
    parser.add_argument("--output-dir", default="benchmark_results")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="seconds to wait between live requests (paces around rate limits; "
        "no retries are introduced)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the selected sample distribution and exit (no API calls)",
    )
    return parser.parse_args(argv)


def _build_settings(args: argparse.Namespace) -> Settings:
    if args.live:
        # Read .env for real API keys and honor the requested provider.
        # Fallback stays off so each live provider is measured in isolation.
        return Settings(
            routing_strategy=args.strategy,
            routing_provider=args.provider,
            routing_model=args.model,
            llm_fallback_enabled=False,
        )
    # Offline: ignore .env entirely and force the deterministic mock provider,
    # so no real/billable API calls are possible.
    return Settings(
        _env_file=None,
        routing_strategy=args.strategy,
        routing_provider="mock",
        routing_model=args.model,
    )


def _select_records(args: argparse.Namespace) -> list:
    """Load the split and apply reproducible stratified subsampling.

    Depends only on (split, sample_size, seed) — not the strategy — so every
    strategy sees identical query IDs.
    """
    records = load_split(args.split, seed=args.seed)
    return stratified_sample(records, args.sample_size, args.seed)


def _resolve_model(args: argparse.Namespace, settings: Settings, registry) -> str | None:
    """Return the actual model the provider will use (or None for keyword)."""
    if args.strategy == "keyword":
        return None
    if args.model:
        return args.model
    try:
        return registry.get(settings.routing_provider).default_model
    except ProviderNotFoundError:
        return None


def _reasoning_effort(provider: str | None, model: str | None) -> str | None:
    """Return the Groq reasoning-effort setting when it applies."""
    if provider != "groq" or not model:
        return None
    if GroqProvider._is_reasoning_model(model):
        return REASONING_EFFORT
    return None


def run(args: argparse.Namespace) -> BenchmarkReport | None:
    """Build the router, run the benchmark, and write artifacts.

    Returns ``None`` for a ``--dry-run`` (no benchmark is executed).
    """
    records = _select_records(args)

    if args.dry_run:
        _print_dry_run(args, records)
        return None

    settings = _build_settings(args)
    registry = build_llm_registry(settings)

    is_llm = args.strategy != "keyword"
    if args.live and is_llm and settings.routing_provider not in registry:
        print(
            f"{settings.routing_provider}: provider is not registered. "
            "Set a non-empty API key in the local .env and retry with --live."
        )
        return None

    router = build_router(settings, registry)

    provider = settings.routing_provider if is_llm else None
    resolved_model = _resolve_model(args, settings, registry)
    config = BenchmarkConfig(
        strategy=args.strategy,
        provider=provider,
        model=args.model if is_llm else None,
        resolved_model=resolved_model,
        dataset_version=DATASET_VERSION,
        split=args.split,
        sample_size=len(records),
        seed=args.seed,
        live=args.live,
        temperature=ROUTING_TEMPERATURE if is_llm else None,
        max_tokens=ROUTING_MAX_TOKENS if is_llm else None,
        reasoning_effort=_reasoning_effort(provider, resolved_model),
        request_delay_seconds=args.request_delay,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    report = asyncio.run(
        run_benchmark(router, records, config, request_delay=args.request_delay)
    )

    run_name = args.run_name or f"{args.strategy}_{args.split}"
    out_dir = Path(args.output_dir) / run_name
    write_results_csv(report, out_dir / "results.csv")
    write_metrics_json(report, out_dir / "metrics.json")
    if args.plots:
        generate_plots([report], out_dir)

    _print_summary(report, out_dir)
    return report


def _print_dry_run(args: argparse.Namespace, records: list) -> None:
    dist = sample_distribution(records)
    print(
        f"\n=== Dry run ({args.strategy}, split={args.split}, "
        f"seed={args.seed}) — NO API calls ==="
    )
    print(f"selected {len(records)} queries (sample_size={args.sample_size}):")
    for agent in sorted(dist):
        print(f"  {agent:<7} {dist[agent]}")
    print(f"first ids: {[r.id for r in records[:6]]}")


def _print_summary(report: BenchmarkReport, out_dir: Path) -> None:
    m = report.metrics
    c = report.config
    live = "LIVE" if c.live else "offline"
    print(f"\n=== Routing benchmark ({c.strategy}, split={c.split}, {live}) ===")
    if not c.live and c.strategy in {"llm", "hybrid"}:
        print(
            "NOTE: offline run uses the mock provider; these are NOT real "
            "model results."
        )
    print(f"provider={c.provider} resolved_model={c.resolved_model} n={m.total}")
    print(f"accuracy={m.accuracy:.4f}  macro_f1={m.macro_f1:.4f}  "
          f"error_rate={m.error_rate:.4f}")
    for cls, pc in m.per_class.items():
        print(
            f"  {cls:<7} P={pc.precision:.3f} R={pc.recall:.3f} "
            f"F1={pc.f1:.3f} (n={pc.support})"
        )
    print(
        f"latency ms (all):        mean={m.latency_ms_mean} "
        f"median={m.latency_ms_median} p95={m.latency_ms_p95}"
    )
    print(
        f"latency ms (successful): mean={m.latency_ms_mean_successful} "
        f"median={m.latency_ms_median_successful} "
        f"p95={m.latency_ms_p95_successful}"
    )
    if m.results_with_tokens == 0:
        token_note = "unavailable"
    elif m.token_totals_complete:
        token_note = "complete"
    else:
        token_note = "PARTIAL"
    print(
        f"tokens: total={m.total_tokens} ({token_note}; "
        f"{m.results_with_tokens}/{m.total} results reported usage)"
    )
    if m.error_rate_by_category:
        print(f"errors by category: {m.error_rate_by_category}")
    print(f"keyword_fallback_rate={m.keyword_fallback_rate}")
    print(f"artifacts written to: {out_dir}")


def main(argv: list[str] | None = None) -> BenchmarkReport | None:
    """CLI entry point."""
    return run(_parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    main()
