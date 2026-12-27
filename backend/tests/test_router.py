"""Tests for the keyword router."""

import pytest

from app.services.router import (
    RAG_AGENT,
    SEARCH_AGENT,
    SQL_AGENT,
    KeywordRouter,
)


@pytest.fixture
def router() -> KeywordRouter:
    return KeywordRouter()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Show me the rows in the users table", SQL_AGENT),
        ("Run a SELECT on the database", SQL_AGENT),
        ("Search the web for the latest news", SEARCH_AGENT),
        ("What is the weather today", SEARCH_AGENT),
        ("Explain the company onboarding policy", RAG_AGENT),
    ],
)
def test_routing_by_keyword(router: KeywordRouter, query: str, expected: str) -> None:
    assert router.route(query) == expected


def test_default_route_is_rag(router: KeywordRouter) -> None:
    assert router.route("tell me something interesting") == RAG_AGENT


def test_sql_takes_precedence_over_search(router: KeywordRouter) -> None:
    # Contains both "database" (sql) and "latest" (search); sql wins by order.
    assert router.route("latest rows in the database") == SQL_AGENT
