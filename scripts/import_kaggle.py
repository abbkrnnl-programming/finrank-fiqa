"""Check a Kaggle zip and copy it into artifacts/. The contents decide which checks are run.

Usage: uv run python scripts/import_kaggle.py ~/Downloads/finrank_01_encode_corpus.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_02_rerank.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_03_embedders.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_04_rerank_v2.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_05_rerank_test.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_06_teacher_train.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_07_students.zip
"""

import argparse
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from finrank import data, dense, embedders, rerank, rerank_v2, student_data, teacher
from finrank.kaggle_import import (
    ImportCheckError,
    import_embedders,
    import_embeddings,
    import_rerankers_v2,
    import_scores,
)
from finrank.runs import ROOT


def load_corpus(folder: Path) -> dict[str, str]:
    """Use the packed dataset if there is one. Its checksum is verified first."""
    packed = folder / "fiqa.zip"
    if packed.exists():
        data.add_local_dataset(packed)
    return data.load_corpus()


def encode_on_cpu(folder: Path, texts: list[str]) -> np.ndarray:
    return dense.encode_documents(dense.load_model(folder / "model"), texts)


def embeddings(zip_path: Path) -> str:
    lowest = import_embeddings(
        zip_path, dense.ARTIFACT_DIR, dense.DOC_CONFIG, load_corpus, encode_on_cpu
    )
    return f"Imported to {dense.ARTIFACT_DIR} (lowest cosine {lowest:.6f})"


def reranker_scores(zip_path: Path) -> str:
    first_stage, run = rerank.first_stage_run()
    queries = data.load_queries("dev") | data.load_queries("test")
    corpus = data.load_corpus()
    inputs = rerank.make_inputs(first_stage, run, queries, corpus)
    largest = import_scores(
        zip_path,
        rerank.ARTIFACT_DIR,
        rerank.CONFIG,
        inputs,
        queries,
        corpus,
        rerank.score_pairs,
    )
    return f"Imported to {rerank.ARTIFACT_DIR} (largest score difference {largest})"


def embedder_vectors(zip_path: Path) -> str:
    dev, train, corpus = data.load_queries("dev"), data.load_queries("train"), data.load_corpus()
    inputs = embedders.make_inputs(dev, train, corpus)
    query_ids = inputs["query_ids"]["dev"] + inputs["query_ids"]["train"]

    @lru_cache(maxsize=1)  # one model at a time, because memory is small
    def model(name: str) -> object:
        return embedders.load_model(name)

    lowest = import_embedders(
        zip_path,
        embedders.ARTIFACT_DIR,
        embedders.CONFIG,
        inputs,
        [(dev | train)[q] for q in query_ids],
        corpus,
        lambda name, texts, kind: embedders.encode(model(name), name, texts, kind),
    )
    return f"Imported to {embedders.ARTIFACT_DIR} (lowest cosine {lowest})"


def reranker_v2_scores(zip_path: Path) -> str:
    queries, corpus = data.load_queries("dev"), data.load_corpus()
    inputs = rerank_v2.notebook_inputs(queries, corpus)
    pairs = rerank_v2.pair_texts(inputs, queries, corpus)
    results = import_rerankers_v2(
        zip_path,
        rerank_v2.ARTIFACT_DIR,
        rerank_v2.CONFIG,
        inputs,
        pairs,
        rerank_v2.check_rows(len(pairs)),
        rerank_v2.LOCAL_CHECKS,
        (rerank_v2.DEPTH, rerank_v2.SMALL_DEPTH),
        rerank_v2.score_pairs,
    )
    for name in rerank_v2.CONFIG["rerankers"]:
        if name not in rerank_v2.LOCAL_CHECKS:
            print(f"{name} does not fit on this Mac: checked only on Kaggle, in float32")
    return f"Imported to {rerank_v2.ARTIFACT_DIR} ({results})"


def test_scores(zip_path: Path) -> str:
    """TEST scores of the frozen v2 system. No labels are loaded here."""
    queries, corpus = data.load_queries("test"), data.load_corpus()
    inputs, config = rerank_v2.frozen_inputs(queries, corpus), rerank_v2.frozen_config()
    pairs = rerank_v2.pair_texts(inputs, queries, corpus)
    results = import_rerankers_v2(
        zip_path,
        rerank_v2.TEST_ARTIFACT_DIR,
        config,
        inputs,
        pairs,
        rerank_v2.check_rows(len(pairs)),
        {n: c for n, c in rerank_v2.LOCAL_CHECKS.items() if n in config["rerankers"]},
        (rerank_v2.DEPTH, rerank_v2.DEPTH),
        rerank_v2.score_pairs,
        "pairs_v2_test.json",
    )
    return f"Imported to {rerank_v2.TEST_ARTIFACT_DIR} ({results})"


def teacher_scores(zip_path: Path) -> str:
    """Qwen's scores for the TRAIN queries. The lists have different lengths, so it is one row."""
    queries, corpus = data.load_queries("train"), data.load_corpus()
    inputs = teacher.notebook_inputs(data.load_qrels("train"), queries, corpus)
    pairs = rerank_v2.pair_texts(inputs, queries, corpus)
    results = import_rerankers_v2(
        zip_path,
        teacher.ARTIFACT_DIR,
        teacher.config(),
        inputs,
        pairs,
        rerank_v2.check_rows(len(pairs)),
        {},  # Qwen does not fit on this Mac: checked only on Kaggle, in float32
        (len(pairs), len(pairs)),
        rerank_v2.score_pairs,
        teacher.PAIRS_FILE,
        one_row=True,
    )
    return f"Imported to {teacher.ARTIFACT_DIR} ({results})"


def students(zip_path: Path) -> str:
    """The trained v3 students and their scores. No DEV labels are loaded here."""
    # Imported here because it loads PyTorch.
    from finrank import student_import

    inputs = student_data.make_inputs()
    queries = data.load_queries("train") | data.load_queries("dev")
    reports = ROOT / "reports" / "v3_runs"
    result = student_import.import_students(
        zip_path, student_import.ARTIFACT_DIR, reports, inputs, queries, data.load_corpus()
    )
    return f"Imported to {student_import.ARTIFACT_DIR} ({result})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    zip_path = parser.parse_args().zip_path
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    kinds = {
        "pairs.json": reranker_scores,
        "inputs.json": embedder_vectors,
        "pairs_v2.json": reranker_v2_scores,
        "pairs_v2_test.json": test_scores,
        teacher.PAIRS_FILE: teacher_scores,
        "minilm-l6_untrained/result.json": students,
    }
    run_import = next((kinds[name] for name in kinds if name in names), embeddings)
    try:
        print(run_import(zip_path))
    except ImportCheckError as error:
        sys.exit(f"Not imported: {error}")


if __name__ == "__main__":
    main()
