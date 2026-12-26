"""Cross-encoder reranking: which pairs are scored on Kaggle, and scoring a few on this Mac."""

import base64
import hashlib
import json
import zlib
from typing import Any

import numpy as np

from finrank.evaluate import Run, rank_documents
from finrank.runs import ROOT, load_run

ARTIFACT_DIR = ROOT / "artifacts" / "rerank"
DEPTH = 100
# The Kaggle notebook must use exactly these settings; the import checks it.
CONFIG: dict[str, Any] = {
    "rerankers": {
        "ms-marco-MiniLM-L-6-v2": {
            "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        },
        "bge-reranker-v2-m3": {
            "model": "BAAI/bge-reranker-v2-m3",
            "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        },
    },
    "max_length": 512,
    "dtype": "float32",
    "score": "raw logit",
}


def fingerprint(texts: dict[str, str]) -> str:
    """Changes if any id, any text or the order changes."""
    digest = hashlib.sha256()
    for text_id, text in texts.items():
        digest.update(f"{text_id}\0{text}\0".encode())
    return digest.hexdigest()


def first_stage_run() -> tuple[str, Run]:
    """The first stage chosen on DEV, with its rankings for the DEV and then the TEST queries."""
    name = json.loads((ROOT / "reports" / "fusion_dev.json").read_text())["first_stage"]
    dev, test = (load_run(ROOT / "runs" / f"{name}_{split}.trec") for split in ("dev", "test"))
    return name, dev | test


def make_inputs(
    first_stage: str, run: Run, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, Any]:
    """The pairs to score, best document first. Contains no relevance labels."""
    doc_ids = [rank_documents(scores)[:DEPTH] for scores in run.values()]
    if any(len(row) != DEPTH for row in doc_ids):
        raise ValueError(f"every query needs {DEPTH} documents")
    used = sorted({doc_id for row in doc_ids for doc_id in row})
    return {
        "first_stage": first_stage,
        "query_ids": list(run),
        "doc_ids": doc_ids,
        "queries_sha256": fingerprint({q: queries[q] for q in run}),
        "documents_sha256": fingerprint({d: corpus[d] for d in used}),
    }


def pack(inputs: dict[str, Any]) -> str:
    """Compressed text, small enough to sit inside the notebook."""
    return base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()


def score_pairs(name: str, pairs: list[tuple[str, str]]) -> np.ndarray:
    """Raw scores of (query, document) texts on this Mac's CPU. Higher = more relevant."""
    import torch
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        CONFIG["rerankers"][name]["model"],
        revision=CONFIG["rerankers"][name]["revision"],
        max_length=CONFIG["max_length"],
        model_kwargs={"dtype": CONFIG["dtype"]},
        activation_fn=torch.nn.Identity(),
        device="cpu",
    )
    return model.predict(pairs, batch_size=8, show_progress_bar=False).astype(np.float32)
