"""Schemas for benchmark configuration, per-query results, and metrics."""

from pydantic import BaseModel


class QueryResult(BaseModel):
    """Outcome of routing a single benchmark query."""

    query_id: str
    expected: str
    predicted: str | None
    correct: bool
    error: bool
    difficulty: str
    category: str
    strategy: str
    provider: str | None = None
    model: str | None = None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    used_keyword_fallback: bool = False


class BenchmarkConfig(BaseModel):
    """Recorded experiment configuration for reproducibility."""

    strategy: str
    provider: str | None
    model: str | None
    dataset_version: str
    split: str
    sample_size: int
    seed: int
    live: bool
    timestamp: str


class ClassMetrics(BaseModel):
    """Per-class precision/recall/F1 and support."""

    precision: float
    recall: float
    f1: float
    support: int


class BenchmarkMetrics(BaseModel):
    """Aggregate metrics for a benchmark run."""

    total: int
    correct: int
    accuracy: float
    error_rate: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    latency_ms_mean: float
    latency_ms_median: float
    latency_ms_p95: float
    total_input_tokens: int | None
    total_output_tokens: int | None
    total_tokens: int | None
    total_cost_usd: float | None
    keyword_fallback_rate: float
    cross_provider_fallback_rate: float | None


class BenchmarkReport(BaseModel):
    """A complete benchmark report: config, metrics, and per-query results."""

    config: BenchmarkConfig
    metrics: BenchmarkMetrics
    results: list[QueryResult]
