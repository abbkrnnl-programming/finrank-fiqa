import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finrank.kaggle_import import ImportCheckError, import_rerankers_v2
from finrank.rerank_v2 import CONFIG, LOCAL_CHECKS, check_rows, pair_texts, shorten

TOY = {"rerankers": {"a": {}, "b": {}}, "check_dtype": "float32"}
QUERIES = {f"q{i}": f"question {i}" for i in range(6)}
CORPUS = {f"d{i}": "x" * (i + 1) for i in range(5)}
INPUTS = {"query_ids": list(QUERIES), "doc_ids": [list(CORPUS)] * len(QUERIES)}
PAIRS = pair_texts(INPUTS, QUERIES, CORPUS)
ROWS = np.random.default_rng(0).choice(len(PAIRS), size=12, replace=False)


def true_scores(pairs: list[tuple[str, str]]) -> np.ndarray:
    return np.array([int(q[-1]) + 3 * len(d) for q, d in pairs], dtype=np.float32)


def write_zip(folder: Path, noise: float = 0.0, depth: int = 5, **meta: Any) -> Path:  # noqa: ANN401
    scores = true_scores(PAIRS)
    path = folder / "toy.zip"
    settings = {
        "config": TOY,
        "git_hash": "a" * 40,
        "seed": 0,
        "gpu": "toy",
        "timing": {},
        "depth": {"a": depth, "b": 5},
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name in TOY["rerankers"]:
            kept = scores.reshape(6, 5)[:, : settings["depth"][name]]
            half = scores[ROWS].copy()
            half[0] += noise
            for prefix, values in (("scores", kept), ("check", np.stack([half, scores[ROWS]]))):
                with archive.open(f"{prefix}_{name}.npy", "w") as file:
                    np.save(file, values)
        archive.writestr("pairs_v2.json", json.dumps(INPUTS))
        archive.writestr("meta.json", json.dumps(settings | meta))
    return path


def run_import(zip_path: Path, target: Path, shift: float = 0.0, dtype: str = "float32") -> dict:
    def score(name: str, dtype: str, pairs: list[tuple[str, str]]) -> np.ndarray:
        return true_scores(pairs) + np.float32(shift)

    checks = {"a": (dtype, 4)}
    return import_rerankers_v2(zip_path, target, TOY, INPUTS, PAIRS, ROWS, checks, (5, 2), score)


def test_pairs_are_in_query_order_and_shapes_match() -> None:
    assert PAIRS[0] == ("question 0", "x")
    assert PAIRS[5] == ("question 1", "x")


def test_good_zip_is_imported_also_with_a_smaller_depth(tmp_path: Path) -> None:
    results = run_import(write_zip(tmp_path, depth=2), tmp_path / "out")
    assert results["a"]["depth"] == 2
    assert results["a"]["this_mac"]["pairs"] == 4
    assert "this_mac" not in results["b"]
    assert np.load(tmp_path / "out" / "scores_a.npy").shape == (6, 2)


def test_same_precision_is_checked_strictly_and_float16_loosely(tmp_path: Path) -> None:
    path = write_zip(tmp_path)
    with pytest.raises(ImportCheckError, match="largest difference"):
        run_import(path, tmp_path / "out", shift=0.1)
    assert run_import(path, tmp_path / "out", shift=0.1, dtype="float16")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"noise": 0.6}, "largest difference"),
        ({"noise": np.nan}, "NaN"),
        ({"depth": 3}, "depth is 3"),
        ({"config": {}}, "expects"),
    ],
)
def test_bad_zip_is_rejected(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ImportCheckError, match=message):
        run_import(write_zip(tmp_path, **changes), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_settings_are_complete() -> None:
    for settings in CONFIG["rerankers"].values():
        assert len(settings["revision"]) == 40
        assert "{query}" in settings["prompt"] and "{document}" in settings["prompt"]
        assert settings["example_scores"][0] > settings["example_scores"][1]
    assert LOCAL_CHECKS.keys() < CONFIG["rerankers"].keys()
    assert len(set(check_rows(1000))) == 100


def test_shorten_cuts_only_long_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    class Model:
        def tokenizer(self, texts: list[str], max_length: int, **_: Any) -> dict[str, Any]:  # noqa: ANN401
            """One token per character."""
            spans = [[(i, i + 1) for i in range(len(text))][:max_length] for text in texts]
            return {"offset_mapping": spans}

    monkeypatch.setitem(CONFIG, "document_tokens", 3)
    assert shorten(Model(), ["ab", "abcdef", ""]) == ["ab", "abc", ""]
