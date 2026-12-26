"""Combine BM25 and dense search: reciprocal rank fusion, and a convex mix of z-scores."""

from dataclasses import dataclass

import numpy as np

from finrank.evaluate import rank_documents

RRF_K = 60
ALPHA_GRID = [round(0.05 * i, 2) for i in range(21)]  # 0 = only BM25, 1 = only dense


@dataclass
class Candidates:
    """Documents found by either system, each with both real scores."""

    doc_ids: list[str]
    bm25: np.ndarray
    dense: np.ndarray


def merge(
    bm25_top: dict[str, float],
    dense_top: dict[str, float],
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    position: dict[str, int],
) -> Candidates:
    """Union of two result lists. The score arrays cover the whole corpus, so nothing is missing."""
    doc_ids = sorted(bm25_top.keys() | dense_top.keys())
    rows = [position[doc_id] for doc_id in doc_ids]
    return Candidates(doc_ids, bm25_scores[rows], dense_scores[rows])


def ranks(scores: np.ndarray) -> np.ndarray:
    """1 = best. Equal scores share a rank, e.g. all documents without any query word."""
    return 1 + (scores[None, :] > scores[:, None]).sum(axis=1)


def zscore(scores: np.ndarray) -> np.ndarray:
    """Mean 0 and standard deviation 1 within one query. All zeros if the scores are equal."""
    scores = scores.astype(np.float64)
    deviation = scores.std()
    return (scores - scores.mean()) / deviation if deviation > 1e-9 else np.zeros_like(scores)


def rrf(candidates: Candidates, k: int = RRF_K) -> dict[str, float]:
    fused = 1 / (k + ranks(candidates.bm25)) + 1 / (k + ranks(candidates.dense))
    return dict(zip(candidates.doc_ids, fused.tolist(), strict=True))


def convex(candidates: Candidates, alpha: float) -> dict[str, float]:
    fused = alpha * zscore(candidates.dense) + (1 - alpha) * zscore(candidates.bm25)
    return dict(zip(candidates.doc_ids, fused.tolist(), strict=True))


def top(scores: dict[str, float], depth: int) -> dict[str, float]:
    return {doc_id: scores[doc_id] for doc_id in rank_documents(scores)[:depth]}
