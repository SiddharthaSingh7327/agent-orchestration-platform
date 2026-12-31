"""Standardized, provider-independent LLM request/response schemas.

These models are the common contract every provider speaks, regardless of the
underlying vendor (OpenAI, Gemini, Groq, or the offline mock). Keeping them
vendor-neutral lets agents and the orchestrator switch providers freely.
"""

from pydantic import BaseModel, Field, field_validator


class LLMRequest(BaseModel):
    """A single generation request sent to an LLM provider.

    Attributes:
        prompt: The main user prompt. Must be non-empty.
        system_prompt: Optional system/instruction prompt.
        model: Optional model override; falls back to the provider default.
        temperature: Sampling temperature in the range [0.0, 2.0].
        max_tokens: Maximum number of output tokens to generate.
    """

    prompt: str = Field(..., min_length=1, description="Non-empty user prompt.")
    system_prompt: str | None = Field(
        default=None, description="Optional system/instruction prompt."
    )
    model: str | None = Field(
        default=None,
        description="Optional model override; defaults to the provider's model.",
    )
    temperature: float = Field(
        default=0.7, ge=0.0, le=2.0, description="Sampling temperature."
    )
    max_tokens: int = Field(
        default=512, gt=0, description="Maximum number of output tokens."
    )

    @field_validator("prompt")
    @classmethod
    def _prompt_must_not_be_blank(cls, value: str) -> str:
        """Reject prompts that are empty or only whitespace."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("prompt must not be empty or whitespace only")
        return stripped


class LLMResponse(BaseModel):
    """A standardized generation result returned by any provider.

    Token counts and cost are ``None`` when the provider does not report them,
    rather than being fabricated.

    Attributes:
        text: The generated text.
        provider: Name of the provider that produced the response.
        model: Name of the model that was used.
        input_tokens: Prompt token count, or ``None`` if unavailable.
        output_tokens: Completion token count, or ``None`` if unavailable.
        total_tokens: Total token count, or ``None`` if unavailable.
        latency_ms: Wall-clock generation time in milliseconds.
        cost_usd: Estimated cost in USD, or ``None`` if unavailable.
        finish_reason: Why generation stopped (e.g. ``stop`` or ``length``), or
            ``None`` if the provider does not report it. ``length`` signals the
            output was truncated by the token budget.
        reasoning_tokens: Completion tokens spent on hidden reasoning by a
            reasoning model, or ``None`` if unavailable. Useful for diagnosing
            empty/truncated content on models like Groq's GPT-OSS.
    """

    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float
    cost_usd: float | None = None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None
