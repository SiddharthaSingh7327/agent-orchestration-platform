"""Synthetic labeled dataset for routing evaluation.

IMPORTANT: this dataset is **synthetic** — queries are generated from curated
templates for benchmarking the router, not sampled from real user traffic.

It contains 300 unique queries (100 per agent: ``rag``, ``sql``, ``search``).
Each underlying topic yields four surface forms that are variants/paraphrases of
the same intent and therefore share a ``group_id``:

- ``straightforward`` (easy) — direct phrasing.
- ``paraphrase`` (medium) — reworded, same intent.
- ``misleading_keywords`` (hard) — contains keywords that point at a *different*
  agent, while remaining clearly labelable.
- ``challenging`` (hard) — natural, longer phrasing with no obvious keywords.

Splits are stratified by agent and made at the **group** level, so paraphrases
of the same underlying query never straddle the dev/test boundary.
"""

import csv
import random
from pathlib import Path

from pydantic import BaseModel

from app.services.router import RAG_AGENT, SEARCH_AGENT, SQL_AGENT

DATASET_VERSION = "synthetic-routing-v1"

Category = str  # one of the CATEGORIES below
Difficulty = str  # one of easy/medium/hard

CATEGORIES = ("straightforward", "paraphrase", "misleading_keywords", "challenging")
DIFFICULTIES = ("easy", "medium", "hard")


class QueryRecord(BaseModel):
    """A single labeled benchmark query."""

    id: str
    text: str
    expected: str
    difficulty: str
    category: str
    group_id: str


# --- Curated topics (chosen to avoid leaking an agent's own keywords) --------

_RAG_TOPICS = [
    "onboarding policy",
    "parental leave policy",
    "remote work guidelines",
    "expense reimbursement process",
    "security best practices",
    "code review process",
    "incident response runbook",
    "data retention policy",
    "vacation accrual rules",
    "benefits enrollment process",
    "performance review cycle",
    "travel booking rules",
    "procurement process",
    "brand guidelines",
    "API deprecation policy",
    "password rotation rules",
    "laptop replacement policy",
    "diversity and inclusion training",
    "open source contribution policy",
    "customer refund policy",
    "service level agreement definitions",
    "release management process",
    "on-call compensation policy",
    "office access rules",
    "data privacy handling procedure",
]

_SQL_TOPICS = [
    "total revenue last quarter",
    "number of active users this month",
    "count of orders per region",
    "average order value by country",
    "top ten customers by lifetime spend",
    "number of churned subscriptions last month",
    "inventory level for each warehouse",
    "employee headcount per department",
    "number of failed payments yesterday",
    "refund totals grouped by month",
    "number of signups per day last week",
    "average session duration per user",
    "list of products that were never ordered",
    "ten highest paid employees",
    "number of orders above five hundred dollars",
    "customers who have never placed an order",
    "revenue grouped by product category",
    "number of new support tickets per day",
    "total value of overdue invoices",
    "products with stock below the reorder threshold",
    "number of users per country",
    "count of cancelled orders this year",
    "gross margin for each product",
    "repeat purchase rate by cohort",
    "number of shipments delayed beyond two days",
]

_SEARCH_TOPICS = [
    "stock price of Tesla",
    "exchange rate between the US dollar and the euro",
    "final score of last night's Lakers game",
    "population of Canada",
    "CEO of OpenAI",
    "release date of the next iPhone",
    "result of the most recent Formula 1 race",
    "opening hours of the Louvre",
    "flight status of United flight 42",
    "price of Bitcoin",
    "winner of the most recent Eurovision contest",
    "height of the tallest building in the world",
    "schedule for the upcoming Olympics",
    "trending topics on social media right now",
    "gas price in California",
    "outcome of the recent US Senate vote",
    "box office earnings of the top movie this weekend",
    "status of the SpaceX launch",
    "ranking of the top tennis player",
    "traffic conditions on the Golden Gate Bridge",
    "availability of the PlayStation 5 in stores",
    "temperature in Tokyo right now",
    "value of the Nikkei index",
    "release schedule for an upcoming video game",
    "recent earnings report of Apple",
]


def _rag_variants(topic: str) -> list[tuple[Category, Difficulty, str]]:
    return [
        ("straightforward", "easy", f"What is our {topic}?"),
        ("paraphrase", "medium", f"Please summarize our {topic} for me."),
        (
            "misleading_keywords",
            "hard",
            f"According to our internal documentation, what is the latest "
            f"guidance in our {topic}?",
        ),
        (
            "challenging",
            "hard",
            f"A teammate is confused about our {topic}; walk me through what it "
            f"covers and why it matters.",
        ),
    ]


def _sql_variants(topic: str) -> list[tuple[Category, Difficulty, str]]:
    return [
        ("straightforward", "easy", f"Query the database for the {topic}."),
        ("paraphrase", "medium", f"Pull the {topic} from our tables."),
        (
            "misleading_keywords",
            "hard",
            f"Based on today's figures, what is the {topic}?",
        ),
        (
            "challenging",
            "hard",
            f"Leadership needs the exact figure for the {topic}; compute it from "
            f"our records.",
        ),
    ]


def _search_variants(topic: str) -> list[tuple[Category, Difficulty, str]]:
    return [
        ("straightforward", "easy", f"Search the web for the {topic}."),
        (
            "paraphrase",
            "medium",
            f"Find current information online about the {topic}.",
        ),
        ("misleading_keywords", "hard", f"Tell me the up-to-date {topic}."),
        (
            "challenging",
            "hard",
            f"I need the most recent publicly available figures on the {topic} — "
            f"can you look them up?",
        ),
    ]


_AGENT_SPECS = [
    (RAG_AGENT, _RAG_TOPICS, _rag_variants),
    (SQL_AGENT, _SQL_TOPICS, _sql_variants),
    (SEARCH_AGENT, _SEARCH_TOPICS, _search_variants),
]


def build_dataset() -> list[QueryRecord]:
    """Deterministically build the full 300-query synthetic dataset."""
    records: list[QueryRecord] = []
    for agent, topics, variant_fn in _AGENT_SPECS:
        for topic_index, topic in enumerate(topics):
            group_id = f"{agent}-{topic_index:02d}"
            for category, difficulty, text in variant_fn(topic):
                records.append(
                    QueryRecord(
                        id=f"{group_id}-{category}",
                        text=text,
                        expected=agent,
                        difficulty=difficulty,
                        category=category,
                        group_id=group_id,
                    )
                )
    return records


def split_dataset(
    records: list[QueryRecord] | None = None,
    seed: int = 42,
    test_fraction: float = 0.2,
) -> dict[str, list[QueryRecord]]:
    """Split records into reproducible, stratified dev/test sets.

    Splitting is done at the ``group_id`` level and stratified per agent, so
    paraphrases of the same underlying query stay in the same split.
    """
    records = records if records is not None else build_dataset()

    # Collect groups per agent, preserving a deterministic order.
    groups_by_agent: dict[str, list[str]] = {}
    group_members: dict[str, list[QueryRecord]] = {}
    for record in records:
        group_members.setdefault(record.group_id, []).append(record)
        agent_groups = groups_by_agent.setdefault(record.expected, [])
        if record.group_id not in agent_groups:
            agent_groups.append(record.group_id)

    rng = random.Random(seed)
    dev: list[QueryRecord] = []
    test: list[QueryRecord] = []

    for agent in sorted(groups_by_agent):
        groups = sorted(groups_by_agent[agent])
        rng.shuffle(groups)
        n_test = round(len(groups) * test_fraction)
        test_groups = set(groups[:n_test])
        for group_id in groups:
            target = test if group_id in test_groups else dev
            target.extend(group_members[group_id])

    dev.sort(key=lambda r: r.id)
    test.sort(key=lambda r: r.id)
    return {"dev": dev, "test": test}


def stratified_sample(
    records: list[QueryRecord],
    sample_size: int,
    seed: int = 42,
) -> list[QueryRecord]:
    """Return a reproducible, class-balanced subsample of ``records``.

    Selection is stratified by the expected agent, so a size-30 sample yields
    10 ``rag`` / 10 ``sql`` / 10 ``search`` (any remainder is distributed
    deterministically to the alphabetically-first classes). The result depends
    only on ``(records, sample_size, seed)`` — never on the routing strategy —
    so every strategy sees identical query IDs for the same split/size/seed.

    ``sample_size`` of 0 (or >= the number of records) returns the full input.
    Records are returned sorted by id.
    """
    if sample_size <= 0 or sample_size >= len(records):
        return sorted(records, key=lambda r: r.id)

    by_class: dict[str, list[QueryRecord]] = {}
    for record in records:
        by_class.setdefault(record.expected, []).append(record)

    classes = sorted(by_class)
    base, remainder = divmod(sample_size, len(classes))
    quotas = {cls: base for cls in classes}
    for cls in classes[:remainder]:
        quotas[cls] += 1

    rng = random.Random(seed)
    selected: list[QueryRecord] = []
    for cls in classes:
        pool = sorted(by_class[cls], key=lambda r: r.id)
        rng.shuffle(pool)
        selected.extend(pool[: quotas[cls]])

    selected.sort(key=lambda r: r.id)
    return selected


def sample_distribution(records: list[QueryRecord]) -> dict[str, int]:
    """Count records per expected agent (used by the dry-run display)."""
    counts: dict[str, int] = {agent: 0 for agent in sorted({r.expected for r in records})}
    for record in records:
        counts[record.expected] += 1
    return counts


def load_split(name: str, seed: int = 42) -> list[QueryRecord]:
    """Load a named split: ``dev``, ``test``, or ``all``."""
    if name == "all":
        return sorted(build_dataset(), key=lambda r: r.id)
    splits = split_dataset(seed=seed)
    if name not in splits:
        raise ValueError(f"unknown split '{name}' (expected dev, test, or all)")
    return splits[name]


def export_csv(records: list[QueryRecord], path: Path) -> None:
    """Write records to a CSV file (synthetic dataset artifact)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "text", "expected", "difficulty", "category", "group_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(record.model_dump())
