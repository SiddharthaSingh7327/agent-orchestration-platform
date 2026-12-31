"""Tests for the synthetic routing dataset and its splits."""

from app.evaluation.dataset import (
    CATEGORIES,
    DIFFICULTIES,
    build_dataset,
    load_split,
    sample_distribution,
    split_dataset,
    stratified_sample,
)


def test_dataset_size_and_balance() -> None:
    records = build_dataset()
    assert len(records) == 300
    for agent in ("rag", "sql", "search"):
        assert sum(1 for r in records if r.expected == agent) == 100


def test_ids_and_texts_are_unique() -> None:
    records = build_dataset()
    assert len({r.id for r in records}) == 300
    assert len({r.text for r in records}) == 300


def test_fields_are_valid() -> None:
    for r in build_dataset():
        assert r.expected in ("rag", "sql", "search")
        assert r.category in CATEGORIES
        assert r.difficulty in DIFFICULTIES
        assert r.text.strip()


def test_group_members_share_expected_agent() -> None:
    groups: dict[str, set[str]] = {}
    for r in build_dataset():
        groups.setdefault(r.group_id, set()).add(r.expected)
    assert all(len(agents) == 1 for agents in groups.values())


def test_split_is_disjoint_and_complete() -> None:
    splits = split_dataset(seed=42)
    dev_ids = {r.id for r in splits["dev"]}
    test_ids = {r.id for r in splits["test"]}
    assert dev_ids.isdisjoint(test_ids)
    assert len(dev_ids) + len(test_ids) == 300


def test_split_is_reproducible() -> None:
    first = split_dataset(seed=42)
    second = split_dataset(seed=42)
    assert [r.id for r in first["dev"]] == [r.id for r in second["dev"]]
    assert [r.id for r in first["test"]] == [r.id for r in second["test"]]


def test_groups_do_not_straddle_splits() -> None:
    splits = split_dataset(seed=42)
    dev_groups = {r.group_id for r in splits["dev"]}
    test_groups = {r.group_id for r in splits["test"]}
    # No underlying query (group) appears in both splits.
    assert dev_groups.isdisjoint(test_groups)


def test_split_is_stratified_per_agent() -> None:
    splits = split_dataset(seed=42)
    for agent in ("rag", "sql", "search"):
        test_count = sum(1 for r in splits["test"] if r.expected == agent)
        # 20% of 25 groups = 5 groups * 4 variants = 20 queries per agent.
        assert test_count == 20


def test_load_split_all_returns_everything() -> None:
    assert len(load_split("all")) == 300


def test_stratified_sample_30_is_balanced() -> None:
    sample = stratified_sample(load_split("dev"), 30, seed=42)
    dist = sample_distribution(sample)
    assert len(sample) == 30
    assert dist == {"rag": 10, "search": 10, "sql": 10}


def test_stratified_sample_is_reproducible() -> None:
    records = load_split("dev")
    first = stratified_sample(records, 30, seed=42)
    second = stratified_sample(records, 30, seed=42)
    assert [r.id for r in first] == [r.id for r in second]


def test_stratified_sample_differs_with_seed() -> None:
    records = load_split("dev")
    a = [r.id for r in stratified_sample(records, 30, seed=42)]
    b = [r.id for r in stratified_sample(records, 30, seed=7)]
    assert a != b


def test_prefix_slice_is_not_stratified() -> None:
    # Documents the original bug: sorting by id then taking [:30] yields only RAG.
    biased = load_split("dev")[:30]
    assert {r.expected for r in biased} == {"rag"}


def test_full_split_and_held_out_are_unchanged() -> None:
    splits = split_dataset(seed=42)
    assert len(splits["dev"]) == 240
    assert len(splits["test"]) == 60
    # sample_size 0 returns the full split, still stratified overall.
    full = stratified_sample(splits["dev"], 0, seed=42)
    assert [r.id for r in full] == [r.id for r in splits["dev"]]
    dist = sample_distribution(splits["test"])
    assert dist == {"rag": 20, "search": 20, "sql": 20}
