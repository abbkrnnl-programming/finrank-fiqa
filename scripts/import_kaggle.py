"""Check a Kaggle zip and copy it into artifacts/. The contents decide which checks are run.

Usage: uv run python scripts/import_kaggle.py ~/Downloads/finrank_01_encode_corpus.zip
       uv run python scripts/import_kaggle.py ~/Downloads/finrank_02_rerank.zip
"""

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

from finrank import data, dense, rerank
from finrank.kaggle_import import ImportCheckError, import_embeddings, import_scores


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    zip_path = parser.parse_args().zip_path
    with zipfile.ZipFile(zip_path) as archive:
        is_scores = "pairs.json" in archive.namelist()
    try:
        print(reranker_scores(zip_path) if is_scores else embeddings(zip_path))
    except ImportCheckError as error:
        sys.exit(f"Not imported: {error}")


if __name__ == "__main__":
    main()
