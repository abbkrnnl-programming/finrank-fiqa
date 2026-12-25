"""Check the Kaggle embeddings zip and copy it into artifacts/bge-small-en-v1.5/.

Usage: uv run python scripts/import_kaggle.py ~/Downloads/finrank_01_encode_corpus.zip
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from finrank import data, dense
from finrank.kaggle_import import ImportCheckError, import_embeddings


def load_corpus(folder: Path) -> dict[str, str]:
    """Use the packed dataset if there is one. Its checksum is verified first."""
    packed = folder / "fiqa.zip"
    if packed.exists():
        data.add_local_dataset(packed)
    return data.load_corpus()


def encode_on_cpu(folder: Path, texts: list[str]) -> np.ndarray:
    return dense.encode_documents(dense.load_model(folder / "model"), texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    zip_path = parser.parse_args().zip_path
    try:
        lowest = import_embeddings(
            zip_path, dense.ARTIFACT_DIR, dense.DOC_CONFIG, load_corpus, encode_on_cpu
        )
    except ImportCheckError as error:
        sys.exit(f"Not imported: {error}")
    print(f"Imported to {dense.ARTIFACT_DIR} (lowest cosine {lowest:.6f})")


if __name__ == "__main__":
    main()
