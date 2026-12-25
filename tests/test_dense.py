import numpy as np

from finrank import dense


class FakeModel:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str], **options: bool) -> np.ndarray:
        assert options["normalize_embeddings"]
        self.seen += texts
        return np.ones((len(texts), 1))


def unit_vectors(rows: int, seed: int) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(rows, 16)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_search_equals_full_sort() -> None:
    queries, docs = unit_vectors(7, 0), unit_vectors(200, 1)
    doc_ids = [f"d{i}" for i in range(200)]
    # A batch size of 3 also checks that batches are joined correctly.
    run = dense.search([f"q{i}" for i in range(7)], queries, doc_ids, docs, k=10, batch_size=3)
    for i in range(7):
        expected = np.argsort(-(docs @ queries[i]))[:10]
        assert list(run[f"q{i}"]) == [doc_ids[j] for j in expected]


def test_k_larger_than_corpus() -> None:
    run = dense.search(["q"], unit_vectors(1, 0), ["a", "b"], unit_vectors(2, 1), k=100)
    assert set(run["q"]) == {"a", "b"}


def test_prefix_is_only_added_to_queries() -> None:
    model = FakeModel()
    dense.encode_queries(model, ["what is an etf"])
    vectors = dense.encode_documents(model, ["an etf is a fund"])
    assert model.seen == [
        "Represent this sentence for searching relevant passages: what is an etf",
        "an etf is a fund",
    ]
    assert vectors.dtype == np.float32
