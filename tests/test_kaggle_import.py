import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finrank.kaggle_import import ImportCheckError, import_embeddings

DIM = 8
CORPUS = {f"d{i}": str(i) for i in range(60)}
CONFIG = {
    "model": "toy",
    "model_revision": "r1",
    "max_seq_length": 16,
    "doc_prefix": "",
    "dim": DIM,
}


def toy_vectors() -> np.ndarray:
    vectors = np.random.default_rng(1).normal(size=(len(CORPUS), DIM)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def toy_corpus(folder: Path) -> dict[str, str]:
    return CORPUS


def toy_encode(folder: Path, texts: list[str]) -> np.ndarray:
    return toy_vectors()[[int(text) for text in texts]]


def toy_meta() -> dict[str, Any]:
    return {"config": dict(CONFIG), "git_hash": "a" * 40, "seed": 0, "gpu": "toy", "timing": {}}


def write_zip(
    folder: Path,
    vectors: np.ndarray | None = None,
    ids: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    extra: str | None = None,
) -> Path:
    np.save(folder / "embeddings.npy", toy_vectors() if vectors is None else vectors)
    path = folder / "out.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(folder / "embeddings.npy", "embeddings.npy")
        archive.writestr("ids.json", json.dumps(list(CORPUS) if ids is None else ids))
        archive.writestr("meta.json", json.dumps(toy_meta() if meta is None else meta))
        if extra:
            archive.writestr(extra, "x")
    return path


def test_valid_zip_is_imported(tmp_path: Path) -> None:
    target = tmp_path / "artifacts" / "toy"
    assert import_embeddings(write_zip(tmp_path), target, CONFIG, toy_corpus, toy_encode) > 0.999
    np.testing.assert_array_equal(np.load(target / "embeddings.npy"), toy_vectors())
    assert sorted(p.name for p in target.iterdir()) == ["embeddings.npy", "ids.json", "meta.json"]


def with_nan() -> np.ndarray:
    vectors = toy_vectors()
    vectors[3, 2] = np.nan
    return vectors


def narrow() -> np.ndarray:
    vectors = toy_vectors()[:, :4]
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def other_model_meta() -> dict[str, Any]:
    return toy_meta() | {"config": CONFIG | {"model": "other"}}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"vectors": toy_vectors()[:-1]}, "row counts"),
        ({"ids": list(CORPUS)[::-1]}, "ids differ"),
        ({"ids": ["d0"] * len(CORPUS)}, "ids differ"),
        ({"vectors": with_nan()}, "NaN"),
        ({"vectors": toy_vectors() * 2}, "not normalized"),
        ({"vectors": toy_vectors().astype(np.float64)}, "float32"),
        ({"vectors": toy_vectors()[::-1]}, "lowest cosine"),
        ({"vectors": narrow()}, "vector size"),
        ({"meta": other_model_meta()}, "this project expects"),
        ({"meta": toy_meta() | {"git_hash": "unknown"}}, "git_hash"),
        ({"meta": {"config": {}}}, "missing"),
        ({"extra": "../evil.txt"}, "unexpected file"),
        ({"extra": "model/../../evil.txt"}, "unexpected file"),
        ({"extra": "model/weights.pkl"}, "unexpected file"),
    ],
)
def test_bad_zip_is_rejected_and_copies_nothing(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    target = tmp_path / "artifacts" / "toy"
    with pytest.raises(ImportCheckError, match=message):
        import_embeddings(write_zip(tmp_path, **changes), target, CONFIG, toy_corpus, toy_encode)
    assert not target.parent.exists()


def test_existing_target_is_not_overwritten(tmp_path: Path) -> None:
    with pytest.raises(ImportCheckError, match="already exists"):
        import_embeddings(write_zip(tmp_path), tmp_path, CONFIG, toy_corpus, toy_encode)


def test_wrong_local_model_size_is_rejected(tmp_path: Path) -> None:
    def small_encode(folder: Path, texts: list[str]) -> np.ndarray:
        return toy_encode(folder, texts)[:, :4]

    with pytest.raises(ImportCheckError, match="local model gives"):
        import_embeddings(write_zip(tmp_path), tmp_path / "out", CONFIG, toy_corpus, small_encode)


def test_packed_model_is_imported_too(tmp_path: Path) -> None:
    target = tmp_path / "out"
    path = write_zip(tmp_path, extra="model/1_Pooling/config.json")
    import_embeddings(path, target, CONFIG, toy_corpus, toy_encode)
    assert (target / "model" / "1_Pooling" / "config.json").exists()
