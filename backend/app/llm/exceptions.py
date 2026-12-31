"""Standardized, provider-independent LLM exceptions.

Concrete providers wrap vendor SDK errors in these types so callers can handle
failures uniformly. Messages are deliberately generic: they never contain API
keys or raw upstream error text, so sensitive details are not leaked into logs
or API responses. The original exception is still chained via ``__cause__`` for
local debugging.

Each error declares whether it is ``recoverable``. Recoverable errors (timeouts,
rate limits, temporary service failures) are safe to retry or fall back on.
Non-recoverable errors (bad requests, auth/config failures) are not.
"""


class ProviderError(Exception):
    """Base class for all LLM provider failures."""

    #: Whether retrying or falling back to another provider is sensible.
    recoverable: bool = False


class ProviderConfigurationError(ProviderError):
    """Raised when a provider is misconfigured (e.g. missing API key)."""

    recoverable = False


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds its timeout."""

    recoverable = True


class ProviderRateLimitError(ProviderError):
    """Raised when a provider reports rate limiting (HTTP 429)."""

    recoverable = True


class ProviderAuthError(ProviderError):
    """Raised when a provider rejects the credentials (HTTP 401/403)."""

    recoverable = False


class ProviderBadRequestError(ProviderError):
    """Raised when a request is invalid/unprocessable (HTTP 400/404/422)."""

    recoverable = False


class ProviderAPIError(ProviderError):
    """Generic upstream error of unknown recoverability."""

    recoverable = False


class ProviderServiceError(ProviderAPIError):
    """Temporary upstream failure (connection error or HTTP 5xx)."""

    recoverable = True


class FallbackExhaustedError(ProviderError):
    """Raised when cross-provider fallback cannot produce a response.

    Standardized and sanitized: it carries only provider-level attempt metadata
    (never raw upstream text or keys).
    """

    def __init__(self, message: str, attempts: list | None = None) -> None:
        super().__init__(message)
        #: List of ``FallbackAttempt`` records (typed loosely to avoid a cycle).
        self.attempts = attempts or []


def is_recoverable(exc: Exception) -> bool:
    """Return whether an exception is safe to retry / fall back on."""
    return bool(getattr(exc, "recoverable", False))


def failure_category(exc: Exception) -> str:
    """Return a short, sanitized category label for an exception."""
    if isinstance(exc, ProviderTimeoutError):
        return "timeout"
    if isinstance(exc, ProviderRateLimitError):
        return "rate_limit"
    if isinstance(exc, ProviderAuthError):
        return "auth"
    if isinstance(exc, ProviderBadRequestError):
        return "bad_request"
    if isinstance(exc, ProviderConfigurationError):
        return "configuration"
    if isinstance(exc, ProviderServiceError):
        return "service_error"
    if isinstance(exc, ProviderAPIError):
        return "api_error"
    return "error"


def _http_status(exc: Exception) -> int | None:
    """Return an HTTP status code from an SDK exception, if present.

    Inspects only integer status attributes (``status_code``, ``code``). Never
    reads or returns upstream response bodies or messages.
    """
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def classify_exception(provider: str, exc: Exception) -> ProviderError:
    """Map an arbitrary SDK exception to a safe, standardized provider error.

    Classification uses the exception's class name first so it works without
    importing any vendor SDK. When the class name is generic (for example
    Gemini's ``ClientError``), an integer HTTP status on the exception is used
    as a fallback. The returned message is generic and contains no upstream
    text or credentials.

    Args:
        provider: Name of the provider that failed.
        exc: The original exception raised by the SDK.

    Returns:
        A standardized :class:`ProviderError` subclass.
    """
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return ProviderTimeoutError(f"the '{provider}' request timed out")
    if "ratelimit" in name or "toomanyrequests" in name:
        return ProviderRateLimitError(f"the '{provider}' provider is rate limited")
    if (
        "authentication" in name
        or "unauthorized" in name
        or "permissiondenied" in name
        or "forbidden" in name
    ):
        return ProviderAuthError(f"the '{provider}' provider rejected the credentials")
    if (
        "badrequest" in name
        or "unprocessable" in name
        or "invalidrequest" in name
        or "notfound" in name
    ):
        return ProviderBadRequestError(f"the '{provider}' request was invalid")
    if (
        "connection" in name
        or "serviceunavailable" in name
        or "internalserver" in name
        or "servererror" in name
    ):
        return ProviderServiceError(
            f"the '{provider}' provider is temporarily unavailable"
        )

    # Generic SDK errors (e.g. google.genai ClientError) carry an HTTP status.
    status = _http_status(exc)
    if status == 429:
        return ProviderRateLimitError(f"the '{provider}' provider is rate limited")
    if status in {401, 403}:
        return ProviderAuthError(f"the '{provider}' provider rejected the credentials")
    if status in {400, 404, 422}:
        return ProviderBadRequestError(f"the '{provider}' request was invalid")
    if status in {408}:
        return ProviderTimeoutError(f"the '{provider}' request timed out")
    if status in {500, 502, 503, 504}:
        return ProviderServiceError(
            f"the '{provider}' provider is temporarily unavailable"
        )
    return ProviderAPIError(f"the '{provider}' provider returned an error")
