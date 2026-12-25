"""Dense retrieval: bge-small embeddings and exact NumPy search."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from finrank.evaluate import Run
from finrank.runs import ROOT

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

NAME = "bge-small-en-v1.5"
ARTIFACT_DIR = ROOT / "artifacts" / NAME
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# The Kaggle notebook must use exactly these settings; the import checks it.
DOC_CONFIG: dict[str, Any] = {
    "model": "BAAI/bge-small-en-v1.5",
    "model_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "max_seq_length": 512,
    "doc_prefix": "",
    "dim": 384,
}


def load_model(model_dir: Path = ARTIFACT_DIR / "model") -> "SentenceTransformer":
    """Load on CPU from the imported files if present, else from Hugging Face."""
    # Imported here so that search() can be used without loading PyTorch.
    from sentence_transformers import SentenceTransformer

    if model_dir.exists():
        model = SentenceTransformer(str(model_dir), device="cpu")
    else:
        model = SentenceTransformer(
            DOC_CONFIG["model"], revision=DOC_CONFIG["model_revision"], device="cpu"
        )
    model.max_seq_length = DOC_CONFIG["max_seq_length"]
    return model


def encode(model: "SentenceTransformer", texts: list[str], prefix: str) -> np.ndarray:
    """One float32 vector of length 1 per text."""
    vectors = model.encode(
        [prefix + text for text in texts], normalize_embeddings=True, convert_to_numpy=True
    )
    return vectors.astype(np.float32)


def encode_queries(model: "SentenceTransformer", queries: list[str]) -> np.ndarray:
    return encode(model, queries, QUERY_PREFIX)


def encode_documents(model: "SentenceTransformer", texts: list[str]) -> np.ndarray:
    return encode(model, texts, DOC_CONFIG["doc_prefix"])


def search(
    query_ids: list[str],
    query_vectors: np.ndarray,
    doc_ids: list[str],
    doc_vectors: np.ndarray,
    k: int = 100,
    batch_size: int = 256,
) -> Run:
    """Compare every query with every document. Vectors must be normalized."""
    k = min(k, len(doc_ids))
    run: Run = {}
    for start in range(0, len(query_ids), batch_size):
        scores = query_vectors[start : start + batch_size] @ doc_vectors.T
        # argpartition puts the k best first in any order; then sort only those k.
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        for query_id, row, columns in zip(query_ids[start:], scores, top, strict=False):
            columns = columns[np.argsort(-row[columns])]
            run[query_id] = {doc_ids[c]: float(row[c]) for c in columns}
    return run
