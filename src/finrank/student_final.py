"""The final comparison of the v3 students on DEV, by section 7 of reports/v3_plan.md."""

from collections.abc import Callable
from typing import Any

import numpy as np

from finrank.blend import WEIGHTS, best_weight, blend, cross_validate
from finrank.evaluate import Qrels, Run, holm, per_query_scores, randomization_test

SIGNIFICANCE = 0.05
MAX_P95_MS = 500
EQUAL_MARGIN = -0.01  # "as good as v2 quality": the whole interval lies above this
Scores = dict[str, float]  # query id -> nDCG@10
Key = tuple[str, int]  # form and depth


def average(scores: list[Scores]) -> Scores:
    """The mean over the seeds, for every question."""
    return {q: float(np.mean([s[q] for s in scores])) for q in scores[0]}


def alone(dense: Run, student: Run, depth: int) -> Run:
    return {q: blend(dense[q], student[q], depth, 1.0) for q in dense}


def blended(
    dense: Run, seeds: list[Run], qrels: Qrels, depth: int, folds: list[list[str]]
) -> tuple[list[Run], list[float], float]:
    """One held-out run per seed, the weight of each fold, and the best weight on all of DEV.

    All seeds share the weights, which are chosen on the mean over the seeds.
    """
    runs = {
        w: [{q: blend(dense[q], seed[q], depth, w) for q in qrels} for seed in seeds]
        for w in WEIGHTS
    }
    table = {w: average([ndcg(run, qrels) for run in rows]) for w, rows in runs.items()}
    weight_of, chosen = cross_validate(list(qrels), folds, lambda q, w: table[w][q])
    held_out = [{q: runs[weight_of[q]][i][q] for q in qrels} for i in range(len(seeds))]
    return held_out, chosen, best_weight(table, list(qrels))


def ndcg(run: Run, qrels: Qrels) -> Scores:
    return per_query_scores(run, qrels)["ndcg@10"]


def mean(scores: Scores) -> float:
    return float(np.mean(list(scores.values())))


def tests(
    finalist: dict[Key, Scores],
    untrained: dict[Key, Scores],
    dense: Scores,
    quality: Scores,
    chosen: Key,
) -> dict[str, tuple[Scores, Scores]]:
    """The 8 planned comparisons. Three of them depend on the chosen form and depth."""
    form = chosen[0]
    pairs = {f"{f}@{d} vs DenseOn": (s, dense) for (f, d), s in finalist.items()}
    return pairs | {
        "blended@20 vs alone@20": (finalist["blended", 20], finalist["alone", 20]),
        "chosen form: 50 vs 20": (finalist[form, 50], finalist[form, 20]),
        "chosen vs untrained": (finalist[chosen], untrained[chosen]),
        "chosen vs v2 quality": (finalist[chosen], quality),
    }


def decide(
    compare: Callable[[Key], dict[str, tuple[Scores, Scores]]],
    p95_at_50: float | None,
    p_value: Callable[[Scores, Scores], float] = randomization_test,
) -> tuple[Key, dict[str, dict[str, Any]]]:
    """Choose form and depth, with one Holm correction over all 8 tests.

    Some tests depend on the choice, and the corrected p-values depend on all tests. So start with
    the simplest system and repeat until the choice and its own tests agree.
    """
    chosen: Key = ("alone", 20)
    for _ in range(4):
        pairs = compare(chosen)
        raw = {name: p_value(a, b) for name, (a, b) in pairs.items()}
        adjusted = holm(raw)
        rows = {
            name: {"difference": mean(a) - mean(b), "p": raw[name], "p_holm": adjusted[name]}
            for name, (a, b) in pairs.items()
        }

        def better(name: str, rows: dict[str, dict[str, Any]] = rows) -> bool:
            return rows[name]["difference"] > 0 and rows[name]["p_holm"] < SIGNIFICANCE

        form = "blended" if better("blended@20 vs alone@20") else "alone"
        depth = 20
        if form == chosen[0] and better("chosen form: 50 vs 20"):
            if p95_at_50 is None:
                raise ValueError("depth 50 is significantly better: measure its latency first")
            depth = 50 if p95_at_50 < MAX_P95_MS else 20
        if (form, depth) == chosen:
            return chosen, rows
        chosen = (form, depth)
    raise ValueError("the rules do not settle on one system")


def verdicts(
    rows: dict[str, dict[str, Any]], chosen: Key, quality_low: float, p95: float | None
) -> dict[str, bool | None]:
    """Section 8 of the plan. None = the latency is not measured yet."""

    def better(name: str) -> bool:
        return rows[name]["difference"] > 0 and rows[name]["p_holm"] < SIGNIFICANCE

    beats_dense = better(f"{chosen[0]}@{chosen[1]} vs DenseOn")
    fast = None if p95 is None else p95 < MAX_P95_MS
    return {
        "better_than_denseon": beats_dense,
        "fast_enough": fast,
        "success": False if not beats_dense else fast,
        "our_training_helped": better("chosen vs untrained"),
        "as_good_as_v2_quality": quality_low > EQUAL_MARGIN,
        "stretch_goal": better("chosen vs v2 quality"),
    }
