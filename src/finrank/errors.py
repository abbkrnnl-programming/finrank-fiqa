"""Pick single queries for a person to judge, and collect the numbers to judge them by."""

from dataclasses import dataclass

import numpy as np

from finrank.blend import blend
from finrank.evaluate import Qrels, Run, ndcg_at_10, rank_documents
from finrank.fusion import zscore

MAX_WORDS = 15  # short on purpose: the dataset's licence is unclear, see README


@dataclass
class Row:
    """One document of one query. A score is None if the model or the system did not use it."""

    doc_id: str
    labelled: bool
    rank_before: int | None
    rank_after: int | None
    dense: float | None
    dense_z: float | None
    reranker: float | None
    reranker_z: float | None
    final: float | None


def by_id(query_id: str) -> tuple[int, str]:
    """Ids are numbers in FiQA: 868 comes before 1653."""
    return len(query_id), query_id


def most_hurt(before: dict[str, float], after: dict[str, float], count: int) -> list[str]:
    """Largest loss first; among equals, the lowest final score, then the lowest id."""
    loss = {q: round(after[q] - before[q], 9) for q in before}
    order = sorted(loss, key=lambda q: (loss[q], round(after[q], 9), by_id(q)))
    return [q for q in order if loss[q] < 0][:count]


def lowest_fixable(
    before: dict[str, float],
    after: dict[str, float],
    fixable: set[str],
    skip: set[str],
    count: int,
) -> list[str]:
    """Lowest final score first; among equals, the largest loss, then the lowest id."""

    def key(q: str) -> tuple[float, float, tuple[int, str]]:
        return round(after[q], 9), round(after[q] - before[q], 9), by_id(q)

    return sorted(fixable - skip, key=key)[:count]


def fixable_queries(first_stage: Run, qrels: Qrels, depth: int) -> set[str]:
    """Queries with at least one labelled document among the first `depth`."""
    return {
        q
        for q, labels in qrels.items()
        if any(labels.get(d, 0) > 0 for d in rank_documents(first_stage[q])[:depth])
    }


def perfect_reranker(first_stage: Run, qrels: Qrels, depth: int) -> dict[str, float]:
    """nDCG@10 per query if the first `depth` documents were in the best possible order."""
    result = {}
    for q, labels in qrels.items():
        head = rank_documents(first_stage[q])[:depth]
        result[q] = ndcg_at_10(sorted(head, key=lambda d: -labels.get(d, 0)), labels)
    return result


def explain(
    dense: dict[str, float],
    reranker: dict[str, float],
    labels: dict[str, int],
    depth: int,
    weight: float,
) -> dict[str, Row]:
    """Ranks and scores of every ranked or labelled document, in the final order."""
    before = rank_documents(dense)
    mixed = blend(dense, reranker, depth, weight)
    after = rank_documents(mixed)
    head = before[:depth]
    z = {
        name: dict(zip(head, zscore(np.array([s[d] for d in head])).tolist(), strict=True))
        for name, s in (("dense", dense), ("reranker", reranker))
    }
    relevant = [d for d, label in labels.items() if label > 0]
    return {
        d: Row(
            doc_id=d,
            labelled=d in relevant,
            rank_before=before.index(d) + 1 if d in dense else None,
            rank_after=after.index(d) + 1 if d in dense else None,
            dense=dense.get(d),
            dense_z=z["dense"].get(d),
            reranker=reranker[d] if d in head else None,
            reranker_z=z["reranker"].get(d),
            final=mixed[d] if d in head else None,
        )
        for d in [*after, *(d for d in relevant if d not in dense)]
    }


def excerpt(text: str, max_words: int = MAX_WORDS) -> str:
    """The first words on one line, safe inside a Markdown table."""
    words = text.split()
    short = " ".join(words[:max_words]) + (" [...]" if len(words) > max_words else "")
    for character in ("\\", "|", "*", "_", "`", "<", "$"):
        short = short.replace(character, "\\" + character)
    return short


def add_missing_verdicts(verdicts: dict[str, str], query_ids: list[str]) -> dict[str, str]:
    """An empty verdict for every new query. What a person has written is never changed."""
    if extra := verdicts.keys() - set(query_ids):
        raise ValueError(f"verdicts for queries that are not in the lists: {sorted(extra)}")
    return {q: verdicts.get(q, "") for q in query_ids}
