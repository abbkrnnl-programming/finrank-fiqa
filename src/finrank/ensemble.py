"""Mix several rerankers with the first stage, and see where systems fail together."""

from itertools import product

import numpy as np

from finrank.blend import best_weight, cross_validate
from finrank.evaluate import Qrels, Run, rank_documents
from finrank.fusion import zscore

STEPS = 20  # weights are multiples of 1 / STEPS
Weights = tuple[float, ...]


def weight_grid(parts: int) -> list[Weights]:
    """All weights for `parts` scores that are 0 or more and sum to 1."""
    grid = (row for row in product(range(STEPS + 1), repeat=parts - 1) if sum(row) <= STEPS)
    return [tuple(w / STEPS for w in (*row, STEPS - sum(row))) for row in grid]


class Mixer:
    """z-scores of every system over the first `depth` documents of the first stage."""

    def __init__(self, first_stage: Run, systems: dict[str, Run], qrels: Qrels, depth: int) -> None:
        self.first_stage, self.depth, self.query_ids = first_stage, depth, list(qrels)
        ranked = {q: rank_documents(first_stage[q]) for q in self.query_ids}
        self.tail = {q: ranked[q][depth:] for q in self.query_ids}
        # Sorted by id, so that a stable sort breaks ties exactly like rank_documents().
        self.head = {q: sorted(ranked[q][:depth]) for q in self.query_ids}
        self.z = {
            name: np.array(
                [zscore(np.array([run[q][d] for d in self.head[q]])) for q in self.query_ids]
            )
            for name, run in systems.items()
        }
        self.gains = np.array([[qrels[q].get(d, 0) for d in self.head[q]] for q in self.query_ids])
        self.discount = 1 / np.log2(np.arange(2, 12))
        ideal = [sorted(qrels[q].values(), reverse=True)[:10] for q in self.query_ids]
        self.ideal = np.array([np.dot(row, self.discount[: len(row)]) for row in ideal])

    def mix(self, names: list[str], weights: Weights) -> np.ndarray:
        return sum(w * self.z[name] for name, w in zip(names, weights, strict=True))

    def ndcg(self, scores: np.ndarray) -> dict[str, float]:
        """nDCG@10 per query. The same as ndcg_at_10, but fast enough for thousands of mixes."""
        top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        found = np.take_along_axis(self.gains, top, axis=1) @ self.discount[: top.shape[1]]
        return dict(zip(self.query_ids, (found / self.ideal).tolist(), strict=True))

    def cross_validate(
        self, names: list[str], folds: list[list[str]]
    ) -> tuple[Run, list[Weights], Weights]:
        """Held-out rankings, the weights of each fold, and the best weights on all queries."""
        table = {w: self.ndcg(self.mix(names, w)) for w in weight_grid(len(names))}
        weight_of, fold_weights = cross_validate(
            self.query_ids, folds, lambda q, w: table[w][q], list(table)
        )
        run = {}
        mixes = {w: self.mix(names, w) for w in set(fold_weights)}
        for row, q in enumerate(self.query_ids):
            scores = mixes[weight_of[q]][row]
            run[q] = dict(zip(self.head[q], scores.tolist(), strict=True))
            # The rest follow in first-stage order, as in rerank().
            lowest = float(scores.min())
            run[q] |= {d: lowest - 1 - i for i, d in enumerate(self.tail[q])}
        return run, fold_weights, best_weight(table, self.query_ids)


def overlap(first: set[str], second: set[str]) -> dict[str, float]:
    """How often two systems fail on the same queries."""
    either = len(first | second)
    return {
        "first_fails": len(first),
        "second_fails": len(second),
        "both_fail": len(first & second),
        "jaccard": len(first & second) / either if either else 0.0,
    }
