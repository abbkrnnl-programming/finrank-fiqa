"""BM25 keyword search, and tuning of k1 and b."""

from concurrent.futures import ProcessPoolExecutor

import bm25s
import numpy as np
import Stemmer

from finrank.evaluate import Qrels, Run, mean_scores, per_query_scores

K1_GRID = [round(0.6 + 0.1 * i, 1) for i in range(10)]  # 0.6 to 1.5
B_GRID = [round(0.2 + 0.1 * i, 1) for i in range(8)]  # 0.2 to 0.9
VARIANT = "lucene"


def tokenize(texts: list[str]) -> bm25s.tokenization.Tokenized:
    """Lowercase, remove English stopwords, reduce words to their stem."""
    return bm25s.tokenize(
        texts, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False
    )


def word_sets(texts: list[str]) -> list[set[str]]:
    """The distinct words of each text, stemmed and without stopwords, as BM25 sees them."""
    words = bm25s.tokenize(
        texts,
        stopwords="en",
        stemmer=Stemmer.Stemmer("english"),
        show_progress=False,
        return_ids=False,
    )
    return [set(text) for text in words]


def build_index(tokens: bm25s.tokenization.Tokenized, k1: float, b: float) -> bm25s.BM25:
    index = bm25s.BM25(method=VARIANT, k1=k1, b=b)
    index.index(tokens, show_progress=False)
    return index


def search(index: bm25s.BM25, doc_ids: list[str], queries: dict[str, str], k: int = 100) -> Run:
    rows, scores = index.retrieve(
        tokenize(list(queries.values())), k=min(k, len(doc_ids)), show_progress=False
    )
    ids = np.array(doc_ids)
    # A score of 0 means no query word occurs in the document.
    return {
        query_id: {str(d): float(s) for d, s in zip(ids[rows[i]], scores[i], strict=True) if s > 0}
        for i, query_id in enumerate(queries)
    }


def score_all(index: bm25s.BM25, query: str, size: int) -> np.ndarray:
    """The BM25 score of every document (size = number of documents) for one query."""
    words = bm25s.tokenize(
        [query],
        stopwords="en",
        stemmer=Stemmer.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )[0]
    return index.get_scores(words) if words else np.zeros(size, dtype=np.float32)


def score_k1(
    k1: float,
    b_grid: list[float],
    tokens: bm25s.tokenization.Tokenized,
    doc_ids: list[str],
    queries: dict[str, str],
    qrels: Qrels,
) -> list[dict[str, float]]:
    results = []
    for b in b_grid:
        run = search(build_index(tokens, k1, b), doc_ids, queries)
        results.append({"k1": k1, "b": b} | mean_scores(per_query_scores(run, qrels)))
    return results


def tune(
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: Qrels,
    k1_grid: list[float] = K1_GRID,
    b_grid: list[float] = B_GRID,
    workers: int = 4,
) -> list[dict[str, float]]:
    """Score every (k1, b) pair, best nDCG@10 first. Pass DEV queries and labels only."""
    fixed = (b_grid, tokenize(list(corpus.values())), list(corpus), queries, qrels)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(score_k1, k1, *fixed) for k1 in k1_grid]
        results = [row for job in jobs for row in job.result()]
    return sorted(results, key=lambda row: -row["ndcg@10"])
