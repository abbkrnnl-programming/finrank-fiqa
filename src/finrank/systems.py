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

import numpy as np

from finrank import bm25, dense
from finrank.evaluate import Qrels, Run, bootstrap_ci, mean_scores, per_query_scores
from finrank.runs import ROOT

WARMUP_QUERIES = 20
DEPTH = 100


@dataclass
class System:
    config: dict[str, Any]
    index_bytes: int
    search: Callable[[str], dict[str, float]]  # query text -> document id -> score


def bm25_system(corpus: dict[str, str], k1: float, b: float) -> System:
    doc_ids = list(corpus)
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), k1, b)
    with tempfile.TemporaryDirectory() as folder:
        index.save(folder)
        index_bytes = sum(file.stat().st_size for file in Path(folder).iterdir())
    config = {
        "k1": k1,
        "b": b,
        "variant": bm25.VARIANT,
        "stopwords": "en",
        "stemmer": "english",
        "depth": DEPTH,
    }
    return System(
        config, index_bytes, lambda text: bm25.search(index, doc_ids, {"q": text}, DEPTH)["q"]
    )


def tuned_bm25(corpus: dict[str, str]) -> System:
    best = json.loads((ROOT / "reports" / "bm25_tuning.json").read_text())["config"]
    return bm25_system(corpus, best["k1"], best["b"])


def bge_small(corpus: dict[str, str]) -> System:
    vectors = np.load(dense.ARTIFACT_DIR / "embeddings.npy")
    doc_ids = json.loads((dense.ARTIFACT_DIR / "ids.json").read_text())
    if doc_ids != list(corpus):
        raise ValueError("imported embeddings do not match the corpus")
    model = dense.load_model()

    def search(text: str) -> dict[str, float]:
        query_vector = dense.encode_queries(model, [text])
        return dense.search(["q"], query_vector, doc_ids, vectors, DEPTH)["q"]

    config = dense.DOC_CONFIG | {"query_prefix": dense.QUERY_PREFIX, "depth": DEPTH}
    return System(config, vectors.nbytes, search)


BUILDERS: dict[str, Callable[[dict[str, str]], System]] = {
    "bm25_default": lambda corpus: bm25_system(corpus, k1=0.9, b=0.4),
    "bm25_tuned": tuned_bm25,
    "bge-small": bge_small,
}


def timed_run(system: System, queries: dict[str, str]) -> tuple[Run, dict[str, float]]:
    """Answer queries one by one, as a user would send them, and measure each."""
    for text in list(queries.values())[:WARMUP_QUERIES]:
        system.search(text)  # the first calls are slower and are not measured
    run, milliseconds = {}, []
    for query_id, text in queries.items():
        start = time.perf_counter()
        run[query_id] = system.search(text)
        milliseconds.append((time.perf_counter() - start) * 1000)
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
