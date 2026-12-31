"""Which TRAIN pairs the v3 teacher scores on Kaggle. See reports/v3_plan.md."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from finrank.evaluate import Qrels, Run, rank_documents
from finrank.rerank import fingerprint
from finrank.rerank_v2 import frozen_config
from finrank.runs import ROOT, load_run

ARTIFACT_DIR = ROOT / "artifacts" / "teacher_train"
PAIRS_FILE = "pairs_v3_train.json"
FIRST_STAGE = "denseon"
SEED = 0
HELD_OUT = 500
TOP = 20  # all of these are scored
DEEP = 5  # and this many random ones from the ranks after them, down to 100


def held_out_ids(train_queries: dict[str, str]) -> list[str]:
    """TRAIN queries that no student is trained on. The same ones every time."""
    rng = np.random.default_rng(SEED)
    return rng.choice(sorted(train_queries), size=HELD_OUT, replace=False).tolist()


def candidates(run: Run, qrels: Qrels, corpus: dict[str, str]) -> dict[str, list[str]]:
    """Top 20, 5 random documents from ranks 21-100, and every labelled document.

    Sorted by document id, so the lists do not show which documents are labelled.
    """
    rng = np.random.default_rng(SEED)
    result = {}
    for q, scores in run.items():
        order = rank_documents(scores)
        deep = rng.choice(order[TOP:], size=DEEP, replace=False).tolist()
        labelled = [d for d, label in qrels.get(q, {}).items() if label > 0 and d in corpus]
        result[q] = sorted({*order[:TOP], *deep, *labelled})
    return result


def make_inputs(
    run: Run, qrels: Qrels, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, Any]:
    """The pairs for the notebook. The lists have different lengths."""
    chosen = candidates(run, qrels, corpus)
    used = sorted({d for row in chosen.values() for d in row})
    return {
        "first_stage": FIRST_STAGE,
        "query_ids": list(chosen),
        "doc_ids": list(chosen.values()),
        "queries_sha256": fingerprint({q: queries[q] for q in chosen}),
        "documents_sha256": fingerprint({d: corpus[d] for d in used}),
    }


def notebook_inputs(
    qrels: Qrels, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, Any]:
    run = load_run(ROOT / "runs" / f"{FIRST_STAGE}_train.trec")
    if run.keys() != queries.keys():
        raise ValueError("the run does not cover all TRAIN queries")
    return make_inputs(run, qrels, queries, corpus)


def load_scores(folder: Path = ARTIFACT_DIR) -> Run:
    """The imported scores: query id -> document id -> Qwen's raw score."""
    inputs = json.loads((folder / PAIRS_FILE).read_text())
    (name,) = config()["rerankers"]
    scores = iter(np.load(folder / f"scores_{name}.npy")[0].tolist())
    lists = zip(inputs["query_ids"], inputs["doc_ids"], strict=True)
    run = {q: {d: next(scores) for d in documents} for q, documents in lists}
    if next(scores, None) is not None:
        raise ValueError("more scores than pairs")
    return run


def config() -> dict[str, Any]:
    """The same model, prompt and precision as in v2."""
    return frozen_config()
