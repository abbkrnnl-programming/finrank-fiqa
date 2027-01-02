"""The HTTP service with a toy engine: three documents and a fake model."""

import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from finrank.api import create_app
from finrank.service import Engine, Reranker, load_engine

TEXTS = {"d1": "about stocks", "d2": "about bonds", "d3": "about taxes"}
VECTORS = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)


def toy_engine(reranker: bool = True) -> Engine:
    """Every query points at d1. The reranker prefers d3, then d2."""
    return Engine(
        doc_ids=list(TEXTS),
        texts=TEXTS,
        vectors=VECTORS,
        encode=lambda query: np.array([[1, 0]], dtype=np.float32),
        reranker=Reranker(lambda query, docs: np.array([0.0, 5.0, 9.0]), weight=1.0)
        if reranker
        else None,
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(toy_engine)) as client:
        yield client


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "documents": 3, "reranker": True}


def test_search_returns_ids_scores_text_and_timing(client: TestClient) -> None:
    answer = client.post("/search", json={"query": " stocks? ", "top_k": 2})
    assert answer.status_code == 200
    body = answer.json()
    assert body["query"] == "stocks?"
    assert body["reranked"] is False  # off by default
    assert [r["id"] for r in body["results"]] == ["d1", "d2"]
    assert body["results"][0] == {"id": "d1", "score": 1.0, "text": "about stocks"}
    assert set(body["timing"]) == {"wait_ms", "encode_ms", "search_ms", "total_ms"}


def test_rerank_changes_the_order(client: TestClient) -> None:
    body = client.post("/search", json={"query": "x", "rerank": True}).json()
    assert body["reranked"] is True
    assert [r["id"] for r in body["results"]] == ["d3", "d2", "d1"]
    assert body["timing"]["rerank_ms"] >= 0


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": 5},
        {"query": "x" * 1001},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 51},
        {"query": "x", "top_k": "ten"},
        {"query": "x", "rerank": "yes"},
        {"query": "x", "topk": 5},
    ],
)
def test_bad_input_is_refused(client: TestClient, body: dict) -> None:
    assert client.post("/search", json=body).status_code == 422


def test_rerank_without_a_reranker_is_unavailable() -> None:
    with TestClient(create_app(lambda: toy_engine(reranker=False))) as client:
        assert client.post("/search", json={"query": "x", "rerank": True}).status_code == 503
        assert client.post("/search", json={"query": "x"}).status_code == 200


def test_models_are_loaded_once_and_parallel_requests_agree() -> None:
    loads = []

    def load() -> Engine:
        loads.append(1)
        return toy_engine()

    with TestClient(create_app(load)) as client, ThreadPoolExecutor(8) as pool:
        bodies = [{"query": "x", "rerank": i % 2 == 0} for i in range(40)]
        answers = list(pool.map(lambda b: client.post("/search", json=b).json(), bodies))
    assert loads == [1]
    firsts = [a["results"][0]["id"] for a in answers]
    assert firsts == ["d3", "d1"] * 20


def test_mismatched_index_is_refused() -> None:
    with pytest.raises(ValueError, match="do not match"):
        Engine(["d1"], TEXTS, VECTORS, encode=lambda q: VECTORS[:1])


def test_missing_data_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_service_data"):
        load_engine(tmp_path)


def test_the_service_needs_only_its_own_dependency_group() -> None:
    """The Docker image installs the group "service", without the evaluation packages."""
    code = (
        "import sys\n"
        "for name in ('ranx', 'bm25s', 'Stemmer', 'lightgbm', 'ir_datasets', 'matplotlib'):\n"
        "    sys.modules[name] = None\n"
        "import finrank.api, finrank.embedders, finrank.students\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
