"""Writers for benchmark artifacts: per-query CSV and aggregate JSON."""

import csv
import json
from pathlib import Path

from app.evaluation.schemas import BenchmarkReport

_CSV_FIELDS = [
    "query_id",
    "expected",
    "predicted",
    "correct",
    "error",
    "error_category",
    "difficulty",
    "category",
    "strategy",
    "provider",
    "model",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
    "used_keyword_fallback",
]


def write_results_csv(report: BenchmarkReport, path: Path) -> Path:
    """Write per-query results to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for result in report.results:
            writer.writerow(result.model_dump())
    return path


def write_metrics_json(report: BenchmarkReport, path: Path) -> Path:
    """Write aggregate metrics and the experiment config to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": report.config.model_dump(),
        "metrics": report.metrics.model_dump(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
