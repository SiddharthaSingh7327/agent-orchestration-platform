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
from app.evaluation.dataset import DATASET_VERSION, load_split
from app.evaluation.outputs import write_metrics_json, write_results_csv
from app.evaluation.plots import generate_plots
from app.evaluation.schemas import BenchmarkConfig, BenchmarkReport
from app.services.routing.factory import build_router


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
    return parser.parse_args(argv)


def _build_settings(args: argparse.Namespace) -> Settings:
    if args.live:
        # Read .env for real API keys and honor the requested provider.
        return Settings(
            routing_strategy=args.strategy,
            routing_provider=args.provider,
            routing_model=args.model,
        )
    # Offline: ignore .env entirely and force the deterministic mock provider,
    # so no real/billable API calls are possible.
    return Settings(
        _env_file=None,
        routing_strategy=args.strategy,
        routing_provider="mock",
        routing_model=args.model,
    )


def run(args: argparse.Namespace) -> BenchmarkReport:
    """Build the router, run the benchmark, and write artifacts."""
    settings = _build_settings(args)
    registry = build_llm_registry(settings)
    router = build_router(settings, registry)

    records = load_split(args.split, seed=args.seed)
    if args.sample_size and args.sample_size > 0:
        records = records[: args.sample_size]

    provider = None if args.strategy == "keyword" else settings.routing_provider
    model = None if args.strategy == "keyword" else args.model
    config = BenchmarkConfig(
        strategy=args.strategy,
        provider=provider,
        model=model,
        dataset_version=DATASET_VERSION,
        split=args.split,
        sample_size=len(records),
        seed=args.seed,
        live=args.live,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    report = asyncio.run(run_benchmark(router, records, config))

    run_name = args.run_name or f"{args.strategy}_{args.split}"
    out_dir = Path(args.output_dir) / run_name
    write_results_csv(report, out_dir / "results.csv")
    write_metrics_json(report, out_dir / "metrics.json")
    if args.plots:
        generate_plots([report], out_dir)

    _print_summary(report, out_dir)
    return report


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
    print(f"provider={c.provider} model={c.model} n={m.total}")
    print(f"accuracy={m.accuracy:.4f}  macro_f1={m.macro_f1:.4f}  "
          f"error_rate={m.error_rate:.4f}")
    for cls, pc in m.per_class.items():
        print(
            f"  {cls:<7} P={pc.precision:.3f} R={pc.recall:.3f} "
            f"F1={pc.f1:.3f} (n={pc.support})"
        )
    print(
        f"latency ms: mean={m.latency_ms_mean} median={m.latency_ms_median} "
        f"p95={m.latency_ms_p95}"
    )
    print(f"keyword_fallback_rate={m.keyword_fallback_rate}")
    print(f"artifacts written to: {out_dir}")


def main(argv: list[str] | None = None) -> BenchmarkReport:
    """CLI entry point."""
    return run(_parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    main()
