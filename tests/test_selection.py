from finrank.selection import choose, choose_embedder, is_fast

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
