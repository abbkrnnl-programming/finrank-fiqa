"""Ranking metrics and statistics over queries."""

from collections.abc import Callable

import numpy as np

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def rank_documents(scores: dict[str, float]) -> list[str]:
    """Best first. Ties are broken by document id, so results are reproducible."""
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def ndcg_at_10(ranking: list[str], labels: dict[str, int]) -> float:
    def dcg(gains: list[int]) -> float:
        return sum(gain / np.log2(rank + 1) for rank, gain in enumerate(gains[:10], start=1))

    ideal = dcg(sorted(labels.values(), reverse=True))
    return dcg([labels.get(doc_id, 0) for doc_id in ranking]) / ideal if ideal else 0.0


def recall_at_100(ranking: list[str], labels: dict[str, int]) -> float:
    relevant = {doc_id for doc_id, label in labels.items() if label > 0}
    return len(relevant.intersection(ranking[:100])) / len(relevant) if relevant else 0.0


def mrr_at_10(ranking: list[str], labels: dict[str, int]) -> float:
    for rank, doc_id in enumerate(ranking[:10], start=1):
        if labels.get(doc_id, 0) > 0:
            return 1 / rank
    return 0.0


METRICS: dict[str, Callable[[list[str], dict[str, int]], float]] = {
    "ndcg@10": ndcg_at_10,
    "recall@100": recall_at_100,
    "mrr@10": mrr_at_10,
}


def per_query_scores(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """Metric -> query id -> score. A query missing from the run scores 0."""
    rankings = {query_id: rank_documents(run.get(query_id, {})) for query_id in qrels}
    return {
        name: {query_id: metric(rankings[query_id], qrels[query_id]) for query_id in qrels}
        for name, metric in METRICS.items()
    }


def mean_scores(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    return {name: float(np.mean(list(scores.values()))) for name, scores in per_query.items()}


def bootstrap_ci(
    scores: dict[str, float], resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95% confidence interval of the mean, resampling queries with replacement."""
    values = np.array(list(scores.values()))
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(n, size=n)].mean() for _ in range(resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def kept_share(
    student: dict[str, float],
    teacher: dict[str, float],
    baseline: dict[str, float],
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """(student - baseline) / (teacher - baseline) of the means, with a 95% interval.

    1 = the student keeps the teacher's whole gain, 0 = none of it, below 0 = worse than the
    baseline. All three are resampled on the same queries. The interval means nothing if the
    teacher's own gain is often 0 or less, so that share is returned too and should be 0.
    """
    if not student.keys() == teacher.keys() == baseline.keys():
        raise ValueError("all systems must be scored on the same queries")
    gains = np.array([[s[q] - baseline[q] for q in baseline] for s in (student, teacher)])
    rng = np.random.default_rng(seed)
    n = gains.shape[1]
    means = np.array([gains[:, rng.integers(n, size=n)].mean(axis=1) for _ in range(resamples)])
    low, high = np.percentile(means[:, 0] / means[:, 1], [2.5, 97.5])
    return {
        "share": float(gains[0].mean() / gains[1].mean()),
        "low": float(low),
        "high": float(high),
        "resamples_without_teacher_gain": float((means[:, 1] <= 0).mean()),
    }


def randomization_test(
    a: dict[str, float], b: dict[str, float], resamples: int = 10_000, seed: int = 0
) -> float:
    """Two-sided paired p-value: if A and B were equal, swapping them would change nothing."""
    if a.keys() != b.keys():
        raise ValueError("both systems must be scored on the same queries")
    differences = np.array([a[query_id] - b[query_id] for query_id in a])
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(resamples):
        signs = rng.choice([-1, 1], size=len(differences))
        # The tolerance keeps equal values equal despite floating-point rounding.
        extreme += abs((signs * differences).mean()) >= observed - 1e-12
    return float((extreme + 1) / (resamples + 1))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values, for when several comparisons are tested together."""
    adjusted: dict[str, float] = {}
    previous = 0.0
    for i, name in enumerate(sorted(p_values, key=p_values.__getitem__)):
        previous = max(previous, min(1.0, p_values[name] * (len(p_values) - i)))
        adjusted[name] = previous
    return adjusted
