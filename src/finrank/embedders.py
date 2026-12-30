"""The v2 embedding models: settings, what Kaggle encodes, and encoding a few texts on this Mac."""

import json
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from finrank.rerank import fingerprint
from finrank.runs import ROOT

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

ARTIFACT_DIR = ROOT / "artifacts" / "embedders"
TRAIN_SEED = 0
BATCH_SIZE = 8  # on this Mac's CPU
Kind = Literal["query", "document"]
# The Kaggle notebook must use exactly these settings; the import checks it.
# The prompts are the ones from the model cards. gte-modernbert-base uses none.
CONFIG: dict[str, Any] = {
    "embedders": {
        "denseon": {
            "model": "lightonai/DenseOn",
            "revision": "cb9947ebccb33862d24e3c7ca2edb25e51acd887",
            "query_prompt": "query: ",
            "document_prompt": "document: ",
            "dim": 768,
        },
        "gte-modernbert": {
            "model": "Alibaba-NLP/gte-modernbert-base",
            "revision": "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
            "query_prompt": "",
            "document_prompt": "",
            "dim": 768,
        },
        "qwen3-0.6b": {
            "model": "Qwen/Qwen3-Embedding-0.6B",
            "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            "query_prompt": "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:",
            "document_prompt": "",
            "dim": 1024,
        },
    },
    "max_seq_length": 512,
    "dtype": "float32",
    "train_queries": 1000,
}


def train_sample(train_queries: dict[str, str], size: int = CONFIG["train_queries"]) -> list[str]:
    """The same random TRAIN query ids every time."""
    rng = np.random.default_rng(TRAIN_SEED)
    return rng.choice(sorted(train_queries), size=size, replace=False).tolist()


def make_inputs(
    dev_queries: dict[str, str], train_queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, Any]:
    """Which queries to encode, and checksums of all texts. Contains no relevance labels."""
    queries = {
        "dev": dict(sorted(dev_queries.items())),
        "train": {q: train_queries[q] for q in train_sample(train_queries)},
    }
    return {
        "query_ids": {split: list(texts) for split, texts in queries.items()},
        "queries_sha256": fingerprint(queries["dev"] | queries["train"]),
        "documents_sha256": fingerprint(corpus),
    }


def load_model(name: str) -> "SentenceTransformer":
    # Imported here so that the rest of this module can be used without loading PyTorch.
    from sentence_transformers import SentenceTransformer

    settings = CONFIG["embedders"][name]
    model = SentenceTransformer(
        settings["model"],
        revision=settings["revision"],
        model_kwargs={"dtype": CONFIG["dtype"], "attn_implementation": "sdpa"},
        device="cpu",
    )
    model.max_seq_length = CONFIG["max_seq_length"]
    return model


def encode(model: "SentenceTransformer", name: str, texts: list[str], kind: Kind) -> np.ndarray:
    """One float32 vector of length 1 per text, with the model's own prompt."""
    prompt = CONFIG["embedders"][name][f"{kind}_prompt"]
    vectors = model.encode(
        [prompt + text for text in texts],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


def load_vectors(name: str) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Imported document ids, document vectors, and query id -> vector (DEV and TRAIN)."""
    inputs = json.loads((ARTIFACT_DIR / "inputs.json").read_text())
    query_ids = inputs["query_ids"]["dev"] + inputs["query_ids"]["train"]
    queries = np.load(ARTIFACT_DIR / f"{name}_queries.npy")
    return (
        json.loads((ARTIFACT_DIR / "doc_ids.json").read_text()),
        np.load(ARTIFACT_DIR / f"{name}_documents.npy"),
        dict(zip(query_ids, queries, strict=True)),
    )
