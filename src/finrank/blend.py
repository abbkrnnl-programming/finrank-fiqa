"""Blend reranker and dense scores, with the weight chosen by cross-validation."""

from collections.abc import Callable

import numpy as np

from finrank.evaluate import rank_documents
from finrank.fusion import zscore

WEIGHTS = [round(0.05 * i, 2) for i in range(21)]  # 0 = only dense, 1 = only the reranker
FOLDS = 5


def blend(
    dense: dict[str, float], reranker: dict[str, float], depth: int, weight: float
) -> dict[str, float]:
    """weight * z(reranker) + (1 - weight) * z(dense) over the first `depth` documents.

    z-scores are computed within one query, over exactly these documents. The rest follow
    in dense order, as in rerank().
    """
    order = rank_documents(dense)
    head = order[:depth]
    mixed = weight * zscore(np.array([reranker[doc_id] for doc_id in head]))
    mixed += (1 - weight) * zscore(np.array([dense[doc_id] for doc_id in head]))
    lowest = float(mixed.min())
    result = dict(zip(head, mixed.tolist(), strict=True))
    return result | {doc_id: lowest - 1 - i for i, doc_id in enumerate(order[depth:])}


def make_folds(query_ids: list[str], count: int = FOLDS, seed: int = 0) -> list[list[str]]:
    """Random groups of nearly equal size. Every query is in exactly one."""
    shuffled = np.random.default_rng(seed).permutation(sorted(query_ids)).tolist()
    return [shuffled[i::count] for i in range(count)]


def best_weight(scores: dict[float, dict[str, float]], query_ids: list[str]) -> float:
    """The weight with the highest mean score on these queries. The smaller one wins a tie."""
    means = {w: float(np.mean([by_query[q] for q in query_ids])) for w, by_query in scores.items()}
    top = max(means.values())
    return min(w for w, mean in means.items() if mean >= top - 1e-12)


def cross_validate(
    query_ids: list[str],
    folds: list[list[str]],
    score: Callable[[str, float], float],
    weights: list[float] = WEIGHTS,
) -> tuple[dict[str, float], list[float]]:
    """The weight for each query, always chosen without that query's fold, and one per fold."""
    scores = {w: {q: score(q, w) for q in query_ids} for w in weights}
    chosen = []
    weight_of = {}
    for fold in folds:
        held_out = set(fold)
        weight = best_weight(scores, [q for q in query_ids if q not in held_out])
        chosen.append(weight)
        weight_of |= dict.fromkeys(fold, weight)
    return weight_of, chosen
