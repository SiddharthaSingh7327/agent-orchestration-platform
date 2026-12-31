"""Schemas for benchmark configuration, per-query results, and metrics."""

from pydantic import BaseModel, Field


class QueryResult(BaseModel):
    """Outcome of routing a single benchmark query."""

    query_id: str
    expected: str
    predicted: str | None
    correct: bool
    error: bool
    # Sanitized failure category when ``error`` is True (e.g. ``rate_limit``,
    # ``timeout``, ``invalid_classification``); ``None`` on success. Never
    # contains upstream text or credentials.
    error_category: str | None = None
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
    # ``model`` is the requested override (may be None); ``resolved_model`` is
    # the actual model the provider will use after applying its default.
    model: str | None
    resolved_model: str | None = None
    dataset_version: str
    split: str
    sample_size: int
    seed: int
    live: bool
    # Inference / execution settings actually used for the run.
    temperature: float | None = None
    max_tokens: int | None = None
    # Groq GPT-OSS reasoning effort actually requested; None when not applicable.
    reasoning_effort: str | None = None
    request_delay_seconds: float = 0.0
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
    # Latency over ALL attempts (includes fast-failing/rate-limited requests).
    latency_ms_mean: float
    latency_ms_median: float
    latency_ms_p95: float
    # Latency over SUCCESSFUL requests only (clean signal of model latency).
    latency_ms_mean_successful: float = 0.0
    latency_ms_median_successful: float = 0.0
    latency_ms_p95_successful: float = 0.0
    total_input_tokens: int | None
    total_output_tokens: int | None
    total_tokens: int | None
    # Token totals are summed only over results that reported usage. When some
    # results lack token data (errors or providers that omit usage), the totals
    # are partial — ``token_totals_complete`` flags this explicitly.
    token_totals_complete: bool = True
    results_with_tokens: int = 0
    total_cost_usd: float | None
    error_rate_by_category: dict[str, int] = Field(default_factory=dict)
    keyword_fallback_rate: float
    cross_provider_fallback_rate: float | None


class BenchmarkReport(BaseModel):
    """A complete benchmark report: config, metrics, and per-query results."""

    config: BenchmarkConfig
    metrics: BenchmarkMetrics
    results: list[QueryResult]
