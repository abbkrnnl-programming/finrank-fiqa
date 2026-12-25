"""Check a Kaggle embeddings zip and copy it into artifacts/<name>/.

Usage: uv run python scripts/import_kaggle.py ~/Downloads/output.zip --name my-embeddings
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import ir_datasets
import numpy as np
from sentence_transformers import SentenceTransformer

from finrank.kaggle_import import ImportCheckError, import_embeddings

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def load_corpus() -> dict[str, str]:
    """FiQA documents as id -> text. Loads no queries and no qrels."""
    return {doc.doc_id: doc.text for doc in ir_datasets.load("beir/fiqa").docs_iter()}


def encode_on_cpu(config: dict[str, Any], texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(config["model"], revision=config["model_revision"], device="cpu")
    model.max_seq_length = config["max_seq_length"]
    return model.encode(
        [config["doc_prefix"] + text for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--name", required=True, help="folder name under artifacts/")
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        parser.error("--name must be a plain folder name")
    try:
        lowest = import_embeddings(
            args.zip_path, ARTIFACTS / args.name, load_corpus(), encode_on_cpu
        )
    except ImportCheckError as error:
        sys.exit(f"Not imported: {error}")
    print(f"Imported to artifacts/{args.name} (lowest cosine {lowest:.6f})")


if __name__ == "__main__":
    main()
