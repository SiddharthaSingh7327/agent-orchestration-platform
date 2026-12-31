"""Tests for sanitized provider-exception classification."""

from app.llm.exceptions import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServiceError,
    classify_exception,
    failure_category,
)


class ClientError(Exception):
    """Stand-in for google.genai ClientError: generic name + HTTP status."""

    def __init__(self, code: int, message: str = "SECRET upstream detail") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def test_gemini_client_error_429_is_rate_limit() -> None:
    err = classify_exception("gemini", ClientError(429))
    assert isinstance(err, ProviderRateLimitError)
    assert failure_category(err) == "rate_limit"
    assert "SECRET" not in str(err)


def test_gemini_client_error_401_is_auth() -> None:
    err = classify_exception("gemini", ClientError(401))
    assert isinstance(err, ProviderAuthError)
    assert "SECRET" not in str(err)


def test_gemini_client_error_400_is_bad_request() -> None:
    err = classify_exception("gemini", ClientError(400))
    assert isinstance(err, ProviderBadRequestError)


def test_status_503_is_service_error() -> None:
    err = classify_exception("gemini", ClientError(503))
    assert isinstance(err, ProviderServiceError)
    assert failure_category(err) == "service_error"


def test_class_name_still_wins_over_missing_status() -> None:
    class RateLimitError(Exception):
        pass

    err = classify_exception("groq", RateLimitError("SECRET"))
    assert isinstance(err, ProviderRateLimitError)
    assert "SECRET" not in str(err)
