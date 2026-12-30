"""Where a ranking loses nDCG@10, and how well it does on different kinds of questions."""

from collections.abc import Callable

import numpy as np

from finrank.evaluate import Qrels, ndcg_at_10

LOSSES = ("not in top 100", "in top 100 but not top 10", "in top 10 but imperfect")


def split_loss(ranking: list[str], labels: dict[str, int]) -> dict[str, float]:
    """Split 1 - nDCG@10 into three parts that add up exactly.

    Two imaginary rankings make the split: one with the top 100 in perfect order, and one
    where only the top 10 are in perfect order. Each part is a step between two rankings.
    """

    def perfect_order(doc_ids: list[str]) -> list[str]:
        return sorted(doc_ids, key=lambda doc_id: -labels.get(doc_id, 0))

    best_of_100 = ndcg_at_10(perfect_order(ranking[:100]), labels)
    best_of_10 = ndcg_at_10(perfect_order(ranking[:10]), labels)
    parts = (1 - best_of_100, best_of_100 - best_of_10, best_of_10 - ndcg_at_10(ranking, labels))
    return dict(zip(LOSSES, parts, strict=True))


def recall_curve(
    rankings: dict[str, list[str]], qrels: Qrels, cutoffs: list[int]
) -> dict[int, float]:
    """Mean share of a query's labelled answers that are in the first k documents."""
    totals = dict.fromkeys(cutoffs, 0.0)
    for query_id, labels in qrels.items():
        relevant = {doc_id for doc_id, label in labels.items() if label > 0}
        for k in cutoffs:
            totals[k] += len(relevant.intersection(rankings[query_id][:k])) / len(relevant)
    return {k: total / len(qrels) for k, total in totals.items()}


def word_overlap(query: set[str], answers: list[set[str]]) -> float:
    """Share of the query's words found in the labelled answer that shares the most of them."""
    if not query:
        return 0.0
    return max((len(query & answer) / len(query) for answer in answers), default=0.0)


def group(values: dict[str, float], limits: list[float]) -> dict[int, list[str]]:
    """Query ids per bin. A value goes into the first bin whose upper limit it does not exceed."""
    bins: dict[int, list[str]] = {i: [] for i in range(len(limits) + 1)}
    for query_id, value in values.items():
        bins[int(np.searchsorted(limits, value, side="left"))].append(query_id)
    return bins


def rank_changes(
    before: dict[str, list[str]], after: dict[str, list[str]], qrels: Qrels
) -> list[tuple[int, int]]:
    """(old rank, new rank) of every labelled answer that is in both rankings."""
    pairs = []
    for query_id, labels in qrels.items():
        for doc_id, label in labels.items():
            if label > 0 and doc_id in before[query_id] and doc_id in after[query_id]:
                old, new = before[query_id].index(doc_id), after[query_id].index(doc_id)
                pairs.append((old + 1, new + 1))
    return pairs


def count_moves(pairs: list[tuple[int, int]]) -> dict[str, int]:
    tests: dict[str, Callable[[int, int], bool]] = {
        "up": lambda old, new: new < old,
        "down": lambda old, new: new > old,
        "same": lambda old, new: new == old,
        "into the top 10": lambda old, new: new <= 10 < old,
        "out of the top 10": lambda old, new: old <= 10 < new,
    }
    return {name: sum(test(old, new) for old, new in pairs) for name, test in tests.items()}


def excess_lead(
    model: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float | list[float]]:
    """Memorization check: how much larger is the lead over the baseline on TRAIN than on DEV?

    Input is split -> query id -> score. Comparing leads instead of raw scores allows for TRAIN
    questions being easier or harder. The 95% interval resamples both sets of queries.
    """
    lead = {
        split: np.array([model[split][q] - baseline[split][q] for q in baseline[split]])
        for split in ("train", "dev")
    }
    rng = np.random.default_rng(seed)
    means = {
        split: np.array([rng.choice(values, len(values)).mean() for _ in range(resamples)])
        for split, values in lead.items()
    }
    low, high = np.percentile(means["train"] - means["dev"], [2.5, 97.5])
    return {
        "lead_train": float(lead["train"].mean()),
        "lead_dev": float(lead["dev"].mean()),
        "excess": float(lead["train"].mean() - lead["dev"].mean()),
        "excess_ci95": [float(low), float(high)],
    }
