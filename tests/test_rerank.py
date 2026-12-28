import base64
import json
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finrank import rerank
from finrank.evaluate import rank_documents
from finrank.kaggle_import import ImportCheckError, import_scores

QUERIES = {"q1": "tax", "q2": "loan"}
CORPUS = {f"d{i:03}": f"text {i}" for i in range(120)}
RUN = {
    "q1": {f"d{i:03}": 1 - i / 200 for i in range(100)},
    "q2": {f"d{i:03}": i / 200 for i in range(20, 120)},
}
CONFIG = {"rerankers": {"small": {}, "large": {}}}
SHAPE = (2, 100)


def toy_inputs() -> dict[str, Any]:
    return rerank.make_inputs("toy", RUN, QUERIES, CORPUS)


def true_score(query: str, text: str) -> float:
    return len(query) + int(text.split()[1]) / 10


def toy_score(name: str, pairs: list[tuple[str, str]]) -> np.ndarray:
    return np.array([true_score(q, d) for q, d in pairs], dtype=np.float32)


def toy_scores() -> np.ndarray:
    inputs = toy_inputs()
    rows = zip(inputs["query_ids"], inputs["doc_ids"], strict=True)
    return np.array(
        [[true_score(QUERIES[q], CORPUS[d]) for d in row] for q, row in rows], dtype=np.float32
    )


def write_zip(folder: Path, extra: str | None = None, **changes: Any) -> Path:  # noqa: ANN401
    meta = {"config": CONFIG, "git_hash": "a" * 40, "seed": 0, "gpu": "toy", "timing": {}}
    path = folder / "out.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in CONFIG["rerankers"]:
            with archive.open(f"scores_{name}.npy", "w") as file:
                np.save(file, changes.get(name, toy_scores()))
        archive.writestr("pairs.json", json.dumps(changes.get("inputs", toy_inputs())))
        archive.writestr("meta.json", json.dumps(changes.get("meta", meta)))
        if extra:
            archive.writestr(extra, "x")
    return path


def run_import(zip_path: Path, target: Path) -> dict[str, float]:
    return import_scores(zip_path, target, CONFIG, toy_inputs(), QUERIES, CORPUS, toy_score)


def test_inputs_are_ordered_and_survive_packing() -> None:
    inputs = toy_inputs()
    assert inputs["doc_ids"][0][:2] == ["d000", "d001"]
    assert inputs["doc_ids"][1][:2] == ["d119", "d118"]
    assert json.loads(zlib.decompress(base64.b64decode(rerank.pack(inputs)))) == inputs


def test_rerank_reorders_only_the_top() -> None:
    dense = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
    scores = {"a": -5.0, "b": 2.0, "c": 9.0, "d": 9.0}
    assert rank_documents(rerank.rerank(dense, scores, 2)) == ["b", "a", "c", "d"]
    assert rank_documents(rerank.rerank(dense, scores, 4)) == ["c", "d", "b", "a"]


def test_too_few_documents_are_rejected() -> None:
    with pytest.raises(ValueError, match="100 documents"):
        rerank.make_inputs("toy", {"q1": {"d001": 1.0}}, QUERIES, CORPUS)


def test_fingerprint_sees_changes_in_text_and_order() -> None:
    original = rerank.fingerprint({"a": "x", "b": "y"})
    assert original != rerank.fingerprint({"b": "y", "a": "x"})
    assert original != rerank.fingerprint({"a": "x", "b": "z"})


def test_valid_scores_are_imported(tmp_path: Path) -> None:
    target = tmp_path / "artifacts" / "rerank"
    assert run_import(write_zip(tmp_path), target) == {"small": 0.0, "large": 0.0}
    np.testing.assert_array_equal(np.load(target / "scores_small.npy"), toy_scores())


def with_nan() -> np.ndarray:
    scores = toy_scores()
    scores[1, 5] = np.nan
    return scores


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"small": toy_scores()[:1]}, "row counts"),
        ({"small": toy_scores()[:, :50]}, "row counts"),
        ({"large": with_nan()}, "NaN"),
        ({"large": toy_scores().astype(np.float64)}, "float32"),
        ({"large": toy_scores()[:, ::-1]}, "largest difference"),
        ({"small": toy_scores() + 0.02}, "largest difference"),
        ({"inputs": toy_inputs() | {"query_ids": ["q2", "q1"]}}, "pairs.json differs"),
        ({"inputs": toy_inputs() | {"documents_sha256": "0"}}, "pairs.json differs"),
        ({"meta": {"config": {}}}, "missing"),
        ({"extra": "qrels.tsv"}, "zip holds"),
        ({"extra": "../evil.txt"}, "zip holds"),
    ],
)
def test_bad_scores_are_rejected_and_copy_nothing(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    target = tmp_path / "artifacts" / "rerank"
    with pytest.raises(ImportCheckError, match=message):
        run_import(write_zip(tmp_path, **changes), target)
    assert not target.parent.exists()
