"""Load BEIR FiQA-2018 and guard the test labels."""

import hashlib
import logging
import shutil
import sys
from itertools import combinations
from pathlib import Path
from typing import Literal

import ir_datasets

log = logging.getLogger(__name__)

Split = Literal["train", "dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "dev", "test")
Qrels = dict[str, dict[str, int]]

EVAL_TEST_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_test.py"
FIQA_MD5 = "17918ed23cd04fb15047f73e6c3bd9d9"  # fiqa.zip, as listed by ir_datasets


class TestQrelsGuardError(RuntimeError):
    """Test labels were requested outside scripts/eval_test.py."""

    __test__ = False  # not a pytest class


def load_corpus() -> dict[str, str]:
    """Documents as id -> text, in corpus order, without empty documents."""
    docs = {doc.doc_id: doc.text for doc in ir_datasets.load("beir/fiqa").docs_iter()}
    kept = drop_empty(docs)
    log.info("corpus: %d documents, %d empty dropped", len(docs), len(docs) - len(kept))
    return kept


def drop_empty(docs: dict[str, str]) -> dict[str, str]:
    return {doc_id: text for doc_id, text in docs.items() if text.strip()}


def load_queries(split: Split) -> dict[str, str]:
    queries = {q.query_id: q.text for q in ir_datasets.load(f"beir/fiqa/{split}").queries_iter()}
    log.info("%s: %d queries", split, len(queries))
    return queries


def load_qrels(split: Split) -> Qrels:
    """Labels as query id -> document id -> relevance.

    Test labels are only returned when scripts/eval_test.py is the running program
    AND calls this function itself, so tuning code cannot reach them by accident.
    """
    if split == "test":
        main_file = getattr(sys.modules["__main__"], "__file__", None)
        for path in (main_file, sys._getframe(1).f_code.co_filename):
            if path is None or Path(path).resolve() != EVAL_TEST_SCRIPT:
                raise TestQrelsGuardError("test qrels may only be loaded by scripts/eval_test.py")
    qrels: Qrels = {}
    for row in ir_datasets.load(f"beir/fiqa/{split}").qrels_iter():
        qrels.setdefault(row.query_id, {})[row.doc_id] = row.relevance
    return qrels


def count_qrels(split: Split, corpus: dict[str, str]) -> tuple[int, int]:
    """Number of labels, and how many point to a dropped document.

    Returns only counts, never the labels, so it is safe for the test split.
    """
    doc_ids = [row.doc_id for row in ir_datasets.load(f"beir/fiqa/{split}").qrels_iter()]
    return len(doc_ids), sum(doc_id not in corpus for doc_id in doc_ids)


def assert_disjoint(query_ids: dict[Split, set[str]]) -> None:
    for a, b in combinations(query_ids, 2):
        shared = query_ids[a] & query_ids[b]
        if shared:
            raise ValueError(f"{a} and {b} share {len(shared)} query ids")


def add_local_dataset(zip_path: Path) -> None:
    """Give ir_datasets a local copy of fiqa.zip, so it does not download it."""
    if hashlib.md5(zip_path.read_bytes()).hexdigest() != FIQA_MD5:
        raise ValueError(f"{zip_path.name} is not the official BEIR FiQA file")
    target = ir_datasets.util.home_path() / "downloads" / FIQA_MD5
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(zip_path, target)
