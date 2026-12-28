"""The finished retrieval systems, and timing them one query at a time on this Mac's CPU."""

import json
import platform
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bm25s
import numpy as np

from finrank import bm25, dense, fusion, rerank
from finrank.evaluate import (
    Qrels,
    Run,
    bootstrap_ci,
    mean_scores,
    per_query_scores,
    rank_documents,
)
from finrank.runs import ROOT

WARMUP_QUERIES = 20
DEPTH = 100


@dataclass
class System:
    config: dict[str, Any]
    index_bytes: int
    search: Callable[[str], dict[str, float]]  # query text -> document id -> score


def index_size(index: bm25s.BM25) -> int:
    """Bytes of the saved index, including its vocabulary."""
    with tempfile.TemporaryDirectory() as folder:
        index.save(folder)
        return sum(file.stat().st_size for file in Path(folder).iterdir())


def bm25_system(corpus: dict[str, str], k1: float, b: float) -> System:
    doc_ids = list(corpus)
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), k1, b)
    config = {
        "k1": k1,
        "b": b,
        "variant": bm25.VARIANT,
        "stopwords": "en",
        "stemmer": "english",
        "depth": DEPTH,
    }
    return System(
        config,
        index_size(index),
        lambda text: bm25.search(index, doc_ids, {"q": text}, DEPTH)["q"],
    )


def tuned_settings() -> dict[str, float]:
    return json.loads((ROOT / "reports" / "bm25_tuning.json").read_text())["config"]


def tuned_bm25(corpus: dict[str, str]) -> System:
    best = tuned_settings()
    return bm25_system(corpus, best["k1"], best["b"])


def load_vectors(corpus: dict[str, str]) -> np.ndarray:
    doc_ids = json.loads((dense.ARTIFACT_DIR / "ids.json").read_text())
    if doc_ids != list(corpus):
        raise ValueError("imported embeddings do not match the corpus")
    return np.load(dense.ARTIFACT_DIR / "embeddings.npy")


def bge_small(corpus: dict[str, str]) -> System:
    doc_ids, vectors, model = list(corpus), load_vectors(corpus), dense.load_model()

    def search(text: str) -> dict[str, float]:
        query_vector = dense.encode_queries(model, [text])
        return dense.search(["q"], query_vector, doc_ids, vectors, DEPTH)["q"]

    config = dense.DOC_CONFIG | {"query_prefix": dense.QUERY_PREFIX, "depth": DEPTH}
    return System(config, vectors.nbytes, search)


def candidate_search(corpus: dict[str, str]) -> tuple[Callable[[str], fusion.Candidates], int]:
    """Top 100 of tuned BM25 and of bge-small, merged. Also returns the size of both indexes."""
    doc_ids, vectors, model = list(corpus), load_vectors(corpus), dense.load_model()
    position = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    best = tuned_settings()
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), best["k1"], best["b"])

    def search(text: str) -> fusion.Candidates:
        query_vector = dense.encode_queries(model, [text])
        return fusion.merge(
            bm25.search(index, doc_ids, {"q": text}, DEPTH)["q"],
            dense.search(["q"], query_vector, doc_ids, vectors, DEPTH)["q"],
            bm25.score_all(index, text, len(doc_ids)),
            vectors @ query_vector[0],
            position,
        )

    return search, index_size(index) + vectors.nbytes


def fusion_system(
    corpus: dict[str, str],
    fuse: Callable[[fusion.Candidates], dict[str, float]],
    settings: dict[str, Any],
) -> System:
    search, index_bytes = candidate_search(corpus)
    config = settings | {
        "bm25": tuned_settings(),
        "dense": dense.DOC_CONFIG | {"query_prefix": dense.QUERY_PREFIX},
        "depth": DEPTH,
    }
    return System(config, index_bytes, lambda text: fusion.top(fuse(search(text)), DEPTH))


def rrf_system(corpus: dict[str, str]) -> System:
    return fusion_system(corpus, fusion.rrf, {"fusion": "rrf", "rrf_k": fusion.RRF_K})


def convex_system(corpus: dict[str, str]) -> System:
    """Uses the alpha that scripts/compare_fusion.py chose on DEV."""
    curve = json.loads((ROOT / "reports" / "fusion_alpha_dev.json").read_text())
    alpha = curve["best_alpha"]
    return fusion_system(
        corpus, lambda c: fusion.convex(c, alpha), {"fusion": "convex", "alpha": alpha}
    )


BUILDERS: dict[str, Callable[[dict[str, str]], System]] = {
    "bm25_default": lambda corpus: bm25_system(corpus, k1=0.9, b=0.4),
    "bm25_tuned": tuned_bm25,
    "bge-small": bge_small,
    "rrf": rrf_system,
    "convex": convex_system,
}


def reranked_system(first_stage: System, corpus: dict[str, str], name: str) -> System:
    """The full pipeline: encode the query, search, then rerank the best documents."""
    model_name, depth = rerank.SYSTEMS[name]
    model = rerank.load_model(model_name)

    def search(text: str) -> dict[str, float]:
        found = first_stage.search(text)
        head = rank_documents(found)[:depth]
        scores = rerank.predict(model, [(text, corpus[doc_id]) for doc_id in head])
        return rerank.rerank(found, dict(zip(head, scores.tolist(), strict=True)), depth)

    config = rerank.CONFIG["rerankers"][model_name] | {"depth": depth}
    return System(config, first_stage.index_bytes, search)


def query_times(system: System, queries: dict[str, str], warmup: int) -> tuple[Run, list[float]]:
    """Answer queries one by one, as a user would send them. Times are in milliseconds."""
    for text in list(queries.values())[:warmup]:
        system.search(text)  # the first calls are slower and are not measured
    run, milliseconds = {}, []
    for query_id, text in queries.items():
        start = time.perf_counter()
        run[query_id] = system.search(text)
        milliseconds.append((time.perf_counter() - start) * 1000)
    return run, milliseconds


def timed_run(system: System, queries: dict[str, str]) -> tuple[Run, dict[str, float]]:
    run, milliseconds = query_times(system, queries, WARMUP_QUERIES)
    p50, p95 = np.percentile(milliseconds, [50, 95])
    return run, {"p50_ms": float(p50), "p95_ms": float(p95)}


def summarize(run: Run, qrels: Qrels) -> dict[str, Any]:
    scores = per_query_scores(run, qrels)
    return {
        "queries": len(qrels),
        "metrics": mean_scores(scores),
        "ci95": {name: bootstrap_ci(values) for name, values in scores.items()},
    }


def machine() -> dict[str, str]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
    return {"cpu": cpu.strip(), "macos": platform.mac_ver()[0], "device": "cpu"}
