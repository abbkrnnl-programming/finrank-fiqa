import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finrank.embedders import make_inputs, train_sample
from finrank.kaggle_import import ImportCheckError, import_embedders

CORPUS = {f"d{i}": f"document {i}" for i in range(60)}
DEV = {f"v{i}": f"dev {i}" for i in range(5)}
TRAIN = {f"t{i}": f"train {i}" for i in range(2000)}
CONFIG = {"embedders": {"one": {"dim": 4}, "two": {"dim": 8}}}
INPUTS = make_inputs(DEV, TRAIN, CORPUS)
QUERY_IDS = INPUTS["query_ids"]["dev"] + INPUTS["query_ids"]["train"]
QUERY_TEXTS = [(DEV | TRAIN)[q] for q in QUERY_IDS]


def toy_encode(name: str, texts: list[str], kind: str) -> np.ndarray:
    """A fixed random direction for every (model, kind, text)."""
    dim = CONFIG["embedders"][name]["dim"]
    seeds = [abs(int.from_bytes(f"{name}{kind}{text}".encode(), "big")) for text in texts]
    vectors = np.stack([np.random.default_rng(s).normal(size=dim) for s in seeds])
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def write_zip(folder: Path, changes: dict[str, Any]) -> Path:
    files: dict[str, Any] = {
        "doc_ids.json": list(CORPUS),
        "inputs.json": INPUTS,
        "meta.json": {
            "config": CONFIG,
            "git_hash": "a" * 40,
            "seed": 0,
            "gpu": "toy",
            "timing": {},
        },
    }
    for name in CONFIG["embedders"]:
        files[f"{name}_documents.npy"] = toy_encode(name, list(CORPUS.values()), "document")
        files[f"{name}_queries.npy"] = toy_encode(name, QUERY_TEXTS, "query")
    path = folder / "out.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in (files | changes).items():
            if isinstance(content, np.ndarray):
                with archive.open(name, "w") as file:
                    np.save(file, content)
            else:
                archive.writestr(name, json.dumps(content))
    return path


def run_import(path: Path, target: Path) -> dict[str, float]:
    return import_embedders(path, target, CONFIG, INPUTS, QUERY_TEXTS, CORPUS, toy_encode)


def test_train_sample_is_fixed_and_has_no_repeats() -> None:
    sample = train_sample(TRAIN)
    assert len(set(sample)) == 1000
    assert sample == train_sample(dict(reversed(TRAIN.items())))


def test_inputs_hold_ids_and_checksums_only() -> None:
    assert INPUTS.keys() == {"query_ids", "queries_sha256", "documents_sha256"}
    assert set(INPUTS["query_ids"]) == {"dev", "train"}


def test_valid_zip_is_imported(tmp_path: Path) -> None:
    target = tmp_path / "artifacts"
    lowest = run_import(write_zip(tmp_path, {}), target)
    assert lowest == pytest.approx({"one": 1, "two": 1})
    assert len(list(target.iterdir())) == 7


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"doc_ids.json": list(CORPUS)[::-1]}, "ids differ"),
        ({"inputs.json": INPUTS | {"queries_sha256": "x"}}, "inputs.json differs"),
        ({"two_queries.npy": toy_encode("two", QUERY_TEXTS[:-1], "query")}, "row counts"),
        ({"two_queries.npy": toy_encode("two", QUERY_TEXTS, "document")}, "lowest cosine"),
        ({"one_documents.npy": toy_encode("two", list(CORPUS.values()), "document")}, "size"),
        ({"one_documents.npy": np.full((60, 4), np.nan, np.float32)}, "NaN"),
        ({"qrels.json": {}}, "zip holds"),
    ],
)
def test_bad_zip_is_rejected(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ImportCheckError, match=message):
        run_import(write_zip(tmp_path, changes), tmp_path / "artifacts")
    assert not (tmp_path / "artifacts").exists()
