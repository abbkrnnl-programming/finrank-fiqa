"""Choose systems on DEV.

The rules: reports/selection_rules.md (v1), v2_selection_rules.md and v2_stage2_rules.md.
"""

BASELINE = "bge-small"
SIGNIFICANCE = 0.05
LATENCY_LIMIT_MS = 500


def is_fast(latency: dict[str, float]) -> bool:
    """With too few queries for a p95, the slowest query decides."""
    slow_ms = latency["p95_ms"] if "p95_ms" in latency else latency["max_ms"]
    return slow_ms < LATENCY_LIMIT_MS


def choose(ndcg: dict[str, float], p_holm: dict[str, float], allowed: set[str]) -> str:
    """Best nDCG@10 if significantly better than dense, else dense. Order ndcg by depth."""
    best = max((name for name in ndcg if name in allowed | {BASELINE}), key=ndcg.__getitem__)
    better = ndcg[best] > ndcg[BASELINE] and p_holm[best] < SIGNIFICANCE
    return best if better else BASELINE


def choose_embedder(
    ndcg: dict[str, float], p_holm: dict[str, float], p95_ms: dict[str, float]
) -> str:
    """v2: the best nDCG@10 among models that are significantly better than bge-small and fast."""
    passed = [
        name
        for name in p_holm
        if ndcg[name] > ndcg[BASELINE]
        and p_holm[name] < SIGNIFICANCE
        and p95_ms[name] < LATENCY_LIMIT_MS
    ]
    return max(passed, key=lambda name: (ndcg[name], -p95_ms[name]), default=BASELINE)


def choose_fast(
    single: str, fused: str, ndcg: dict[str, float], p_value: float, p95_ms: float | None
) -> str:
    """v2 stage 2: the single system, unless the fusion is significantly better and fast."""
    if ndcg[fused] <= ndcg[single] or p_value >= SIGNIFICANCE:
        return single
    if p95_ms is None:
        raise ValueError("the fusion is significantly better: measure its latency first")
    return fused if p95_ms < LATENCY_LIMIT_MS else single


def choose_quality(
    ndcg: dict[str, float], p_holm: dict[str, float], fast_ndcg: float
) -> str | None:
    """v2 stage 2: the best system that beats the fast one significantly, or None.

    Order ndcg by depth, pure before blended: the first one wins a tie.
    """
    passed = [n for n, score in ndcg.items() if score > fast_ndcg and p_holm[n] < SIGNIFICANCE]
    return max(passed, key=ndcg.__getitem__, default=None)


def prefer_simpler(
    best: str, ndcg: dict[str, float], p_holm: dict[str, float], simplicity: dict[str, tuple]
) -> str:
    """v2 stage 2b: the simplest of the best system and those not significantly different from it.

    p_holm holds the tests against the best system. The smallest simplicity tuple is the simplest.
    """
    equal = [best, *(name for name, p in p_holm.items() if p >= SIGNIFICANCE)]
    return min(equal, key=lambda name: (simplicity[name], -ndcg[name]))
