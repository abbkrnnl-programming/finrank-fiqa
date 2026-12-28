"""Choose the final systems on DEV. The rules are explained in reports/selection_rules.md."""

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
