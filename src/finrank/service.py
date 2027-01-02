"""The live search service: DenseOn with exact search, and the v3 reranker as an option.

Everything is read from one folder made by scripts/build_service_data.py. It holds the documents and
the models, so it is never committed and never copied into the Docker image.
"""

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from finrank import dense
from finrank.blend import blend
from finrank.evaluate import rank_documents
from finrank.runs import ROOT

DATA_DIR = Path(os.environ.get("FINRANK_DATA", ROOT / "artifacts" / "service"))
RERANK_DEPTH = 50  # as evaluated in v3; also the largest top_k, so every returned score is real


@dataclass
class Reranker:
    score: Callable[[str, list[str]], np.ndarray]  # query, documents -> one score per document
    weight: float  # DenseOn gets the rest


@dataclass
class Engine:
    doc_ids: list[str]
    texts: dict[str, str]
    vectors: np.ndarray
    encode: Callable[[str], np.ndarray]  # query -> one normalized vector, shape (1, dim)
    reranker: Reranker | None = None

    def __post_init__(self) -> None:
        if len(self.doc_ids) != len(self.vectors) or self.texts.keys() != set(self.doc_ids):
            raise ValueError("documents and vectors do not match")
        # One search at a time: it already uses all cores, so parallel searches only get in
        # each other's way and need more memory.
        self._lock = threading.Lock()

    def search(
        self, query: str, top_k: int, rerank: bool
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """The best documents, and the milliseconds of each step."""
        if rerank and self.reranker is None:
            raise ValueError("no reranker is loaded")
        marks = [time.perf_counter()]

        def lap() -> float:
            marks.append(time.perf_counter())
            return round((marks[-1] - marks[-2]) * 1000, 2)

        with self._lock:
            timing = {"wait_ms": lap()}
            vector = self.encode(query)
            timing["encode_ms"] = lap()
            depth = max(top_k, RERANK_DEPTH) if rerank else top_k
            found = dense.search(["q"], vector, self.doc_ids, self.vectors, depth)["q"]
            timing["search_ms"] = lap()
            if rerank:
                head = rank_documents(found)[:RERANK_DEPTH]
                scores = self.reranker.score(query, [self.texts[d] for d in head])
                by_id = dict(zip(head, scores.tolist(), strict=True))
                found = blend(found, by_id, RERANK_DEPTH, self.reranker.weight)
                timing["rerank_ms"] = lap()
        timing["total_ms"] = round((marks[-1] - marks[0]) * 1000, 2)
        results = [
            {"id": d, "score": found[d], "text": self.texts[d]}
            for d in rank_documents(found)[:top_k]
        ]
        return results, timing


def load_engine(folder: Path = DATA_DIR) -> Engine:
    """Load the index and both models on the CPU, and answer one query to warm them up."""
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"{folder} is empty: run scripts/build_service_data.py first")
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from finrank import embedders, students

    meta = json.loads((folder / "meta.json").read_text())
    options = {"dtype": "float32", "attn_implementation": "sdpa"}
    encoder = SentenceTransformer(str(folder / "encoder"), device="cpu", model_kwargs=options)
    encoder.max_seq_length = embedders.CONFIG["max_seq_length"]
    cross_encoder = CrossEncoder(
        str(folder / "reranker"),
        max_length=students.MAX_LENGTH,
        model_kwargs=options,
        activation_fn=torch.nn.Identity(),
        device="cpu",
    )
    texts = json.loads((folder / "documents.json").read_text())
    engine = Engine(
        doc_ids=list(texts),
        texts=texts,
        vectors=np.load(folder / "vectors.npy"),
        encode=lambda query: embedders.encode(encoder, "denseon", [query], "query"),
        reranker=Reranker(
            lambda query, docs: students.predict(cross_encoder, [(query, d) for d in docs]),
            meta["reranker_weight"],
        ),
    )
    engine.search("warm up", 10, rerank=True)
    return engine
