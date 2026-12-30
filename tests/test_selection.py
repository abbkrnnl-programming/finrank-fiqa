import pytest

from finrank.selection import (
    choose,
    choose_embedder,
    choose_fast,
    choose_quality,
    is_fast,
    prefer_simpler,
)

NDCG = {"bge-small": 0.40, "small-20": 0.42, "large-20": 0.45, "large-50": 0.45}
P = {"small-20": 0.01, "large-20": 0.02, "large-50": 0.001}


def test_highest_significant_system_wins_and_ties_go_to_the_smaller_depth() -> None:
    assert choose(NDCG, P, set(NDCG)) == "large-20"


def test_slow_systems_are_left_out() -> None:
    assert choose(NDCG, P, {"small-20"}) == "small-20"
    assert choose(NDCG, P, set()) == "bge-small"


def test_without_significance_dense_is_used() -> None:
    assert choose(NDCG, P | {"large-20": 0.05}, set(NDCG)) == "bge-small"
    assert choose({"bge-small": 0.40, "small-20": 0.3}, {"small-20": 0.001}, {"small-20"}) == (
        "bge-small"
    )


def test_latency_limit() -> None:
    assert is_fast({"p50_ms": 100, "p95_ms": 499})
    assert not is_fast({"p50_ms": 100, "p95_ms": 500})
    assert not is_fast({"p50_ms": 100, "max_ms": 900})


def test_choose_embedder() -> None:
    ndcg = {"bge-small": 0.40, "a": 0.50, "b": 0.48, "c": 0.45}
    p = {"a": 0.001, "b": 0.001, "c": 0.001}
    fast = {"a": 100.0, "b": 100.0, "c": 100.0}
    assert choose_embedder(ndcg, p, fast) == "a"
    assert choose_embedder(ndcg, p, fast | {"a": 500}) == "b"
    assert choose_embedder(ndcg, p | {"a": 0.05}, fast) == "b"
    assert choose_embedder(ndcg | {"b": 0.50}, p, fast | {"b": 99}) == "b"
    assert choose_embedder(ndcg, dict.fromkeys(p, 0.05), fast) == "bge-small"
    assert choose_embedder(ndcg | {"bge-small": 0.6}, p, fast) == "bge-small"


def test_fast_system_needs_significance_and_speed() -> None:
    ndcg = {"dense": 0.5, "fusion": 0.6}
    assert choose_fast("dense", "fusion", ndcg, 0.01, 100) == "fusion"
    assert choose_fast("dense", "fusion", ndcg, 0.01, 600) == "dense"
    assert choose_fast("dense", "fusion", ndcg, 0.2, None) == "dense"
    assert choose_fast("dense", "fusion", {"dense": 0.6, "fusion": 0.5}, 0.01, 100) == "dense"
    with pytest.raises(ValueError, match="latency"):
        choose_fast("dense", "fusion", ndcg, 0.01, None)


def test_quality_system_must_beat_the_fast_one() -> None:
    ndcg = {"a@20": 0.60, "a@50": 0.62, "b@50": 0.62, "c@50": 0.70}
    p_holm = {"a@20": 0.01, "a@50": 0.01, "b@50": 0.01, "c@50": 0.06}
    assert choose_quality(ndcg, p_holm, 0.55) == "a@50"
    assert choose_quality(ndcg, p_holm, 0.65) is None


def test_simpler_system_wins_unless_the_best_is_significantly_better() -> None:
    ndcg = {"one@50": 0.60, "one@20": 0.59, "other@20": 0.58, "three@50": 0.62}
    simplicity = {"one@50": (1, 50), "one@20": (1, 20), "other@20": (1, 20), "three@50": (3, 50)}
    p = {"one@50": 0.5, "one@20": 0.2, "other@20": 0.2}
    assert prefer_simpler("three@50", ndcg, p, simplicity) == "one@20"
    assert prefer_simpler("three@50", ndcg, p | {"one@20": 0.01}, simplicity) == "other@20"
    assert prefer_simpler("three@50", ndcg, dict.fromkeys(p, 0.01), simplicity) == "three@50"
