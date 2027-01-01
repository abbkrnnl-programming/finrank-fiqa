"""The data for kaggle/07_train_students.py: training lists, held-out questions and DEV pairs.

See sections 2, 3 and 7 of reports/v3_plan.md. TRAIN labels are in there, because the students learn
from them. DEV labels are not.
"""

import base64
import hashlib
import json
import lzma
from typing import Any

import numpy as np

from finrank import embedders, teacher
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import Qrels, Run, rank_documents
from finrank.rerank import fingerprint
from finrank.runs import ROOT, load_run

LIST_SIZE = 16
MAX_LABELLED = 6
HELD_OUT_DEPTH = 20
DEV_DEPTH = 50
FILTER_PERCENTILE = "50"
QWEN_WEIGHT = 0.6  # the frozen v2 quality system
SEED = 0


def filter_threshold() -> float:
    """Fixed in the plan, not searched."""
    report = json.loads((ROOT / "reports" / "v3_teacher_scores.json").read_text())
    return report["filter"]["by_percentile"][FILTER_PERCENTILE]["threshold"]


def teacher_scores(
    qwen: dict[str, float], dense: dict[str, float], top: list[str]
) -> dict[str, float]:
    """0.6 * z(Qwen) + 0.4 * z(DenseOn). Mean and deviation always come from the top 20."""
    result = dict.fromkeys(qwen, 0.0)
    for scores, weight in ((qwen, QWEN_WEIGHT), (dense, 1 - QWEN_WEIGHT)):
        reference = np.array([scores[d] for d in top])
        mean, deviation = reference.mean(), reference.std()
        for d in result:
            result[d] += float(weight * (scores[d] - mean) / deviation) if deviation else 0.0
    return result


def choose_documents(
    candidates: list[str], top: set[str], labelled: set[str], rng: np.random.Generator
) -> list[str]:
    """16 documents: the labelled ones (at most 6), then 2/3 from the top 20 and 1/3 from below."""

    def pick(pool: list[str], count: int) -> list[str]:
        return rng.choice(pool, size=count, replace=False).tolist() if count else []

    yes = [d for d in candidates if d in labelled]
    high = [d for d in candidates if d not in labelled and d in top]
    low = [d for d in candidates if d not in labelled and d not in top]
    # More than 6 only if there are not enough other documents.
    chosen = pick(yes, max(min(len(yes), MAX_LABELLED), LIST_SIZE - len(high) - len(low)))
    wanted = LIST_SIZE - len(chosen)
    from_low = min(round(wanted / 3), len(low))
    from_low = max(from_low, wanted - len(high))  # enough, even if many of the top 20 are labelled
    return sorted([*chosen, *pick(high, wanted - from_low), *pick(low, from_low)])


def training_lists(
    qwen: Run, dense: Run, tops: dict[str, list[str]], qrels: Qrels, threshold: float
) -> list[dict[str, Any]]:
    """One list per question. 'removed' = the filter does not allow it as a negative."""
    rng = np.random.default_rng(SEED)
    result = []
    for q, top in tops.items():
        labelled = {d for d, label in qrels[q].items() if label > 0}
        documents = choose_documents(list(qwen[q]), set(top), labelled, rng)
        scores = teacher_scores(qwen[q], dense[q], top)
        result.append(
            {
                "query": q,
                "documents": documents,
                "labelled": [int(d in labelled) for d in documents],
                "removed": [int(d not in labelled and qwen[q][d] > threshold) for d in documents],
                "teacher": [round(scores[d], 2) for d in documents],
            }
        )
    return result


def dense_scores(qwen: Run, run: Run) -> Run:
    """DenseOn's score for every candidate. Some labelled ones are not in its top 100."""
    doc_ids, documents, _ = embedders.load_vectors("denseon")
    position = {d: i for i, d in enumerate(doc_ids)}
    queries = np.load(ROOT / "artifacts" / "denseon_train_queries.npy")
    result = {}
    for q, vector in zip(load_queries("train"), queries, strict=True):
        rows = [position[d] for d in qwen[q]]
        result[q] = dict(zip(qwen[q], (documents[rows] @ vector).tolist(), strict=True))
        largest = max(abs(s - run[q][d]) for d, s in result[q].items() if d in run[q])
        if largest > 1e-4:
            raise ValueError(f"query {q}: vectors and run differ by {largest}")
    return result


def make_inputs() -> dict[str, Any]:
    """Everything the notebook needs, except the texts. The same every time."""
    corpus, train, dev = load_corpus(), load_queries("train"), load_queries("dev")
    qrels = load_qrels("train")
    held_out = sorted(teacher.held_out_ids(train))
    if train.keys() & dev.keys():
        raise ValueError("TRAIN and DEV share questions")
    run, dev_run = (load_run(ROOT / "runs" / f"denseon_{s}.trec") for s in ("train", "dev"))
    qwen = teacher.load_scores()
    used = sorted(train.keys() - set(held_out))
    lists = training_lists(
        qwen,
        dense_scores(qwen, run),
        {q: rank_documents(run[q])[: teacher.TOP] for q in used},
        qrels,
        filter_threshold(),
    )
    held_out_docs = {q: rank_documents(run[q])[:HELD_OUT_DEPTH] for q in held_out}
    dev_docs = {q: rank_documents(dev_run[q])[:DEV_DEPTH] for q in sorted(dev)}
    return add_fingerprints(
        {
            "train": lists,
            "held_out": held_out_docs,
            "held_out_labels": {q: qrels[q] for q in held_out},
            "dev": dev_docs,
        },
        train | dev,
        corpus,
    )


def add_fingerprints(
    inputs: dict[str, Any], queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, Any]:
    """Checksums of the texts, so that the notebook can prove that it reads the same ones."""
    query_ids, doc_ids = text_ids(inputs)
    return inputs | {
        "queries_sha256": fingerprint({q: queries[q] for q in query_ids}),
        "documents_sha256": fingerprint({d: corpus[d] for d in doc_ids}),
    }


def text_ids(inputs: dict[str, Any]) -> tuple[list[str], list[str]]:
    """All question ids and all document ids, sorted."""
    lists = {row["query"]: row["documents"] for row in inputs["train"]}
    rows = lists | inputs["held_out"] | inputs["dev"]
    return sorted(rows), sorted({d for row in rows.values() for d in row})


def inputs_hash(inputs: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


# The project's own files that the notebook runs.
CODE_FILES = ("__init__.py", "evaluate.py", "students.py", "train_student.py", "student_runs.py")


def pack(inputs: dict[str, Any]) -> str:
    """Inputs and code. Like rerank.pack, but smaller: a Kaggle notebook may have about 1 MB."""
    code = {name: (ROOT / "src" / "finrank" / name).read_text() for name in CODE_FILES}
    content = json.dumps({"inputs": inputs, "code": code}).encode()
    return base64.b64encode(lzma.compress(content, preset=9)).decode()
