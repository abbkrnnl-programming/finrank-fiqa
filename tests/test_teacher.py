import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from finrank import teacher
from finrank.kaggle_import import ImportCheckError, import_rerankers_v2
from finrank.rerank_v2 import pair_texts

CORPUS = {f"d{i:03}": f"text {i}" for i in range(130)}
RUN = {q: {f"d{i:03}": 1 - i / 200 for i in range(100)} for q in ("1", "2", "3")}
QRELS = {"1": {"d000": 1, "d120": 1}, "2": {"d050": 1, "empty": 1, "d121": 0}, "3": {}}
QUERIES = {"1": "a", "2": "b", "3": "c"}


def test_candidates_hold_the_top_some_deeper_ones_and_all_labelled() -> None:
    chosen = teacher.candidates(RUN, QRELS, CORPUS)
    top = {f"d{i:03}" for i in range(20)}
    for q, documents in chosen.items():
        assert top <= set(documents) and documents == sorted(set(documents))
        deep = [d for d in documents if 20 <= int(d[1:]) < 100]
        assert 5 <= len(deep) <= 6, q  # 6 if a labelled one is not among the random ones
    assert "d120" in chosen["1"] and "d050" in chosen["2"]
    assert not {"empty", "d121"} & set(chosen["2"])  # no text, and not labelled relevant
    assert len(chosen["3"]) == 25
    assert chosen == teacher.candidates(RUN, QRELS, CORPUS)


def test_inputs_hold_no_labels() -> None:
    inputs = teacher.make_inputs(RUN, QRELS, QUERIES, CORPUS)
    assert inputs.keys() == {
        "first_stage",
        "query_ids",
        "doc_ids",
        "queries_sha256",
        "documents_sha256",
    }
    assert inputs["query_ids"] == list(RUN) and len(inputs["doc_ids"]) == 3


def test_held_out_queries_are_fixed_and_unique() -> None:
    queries = {str(i): "" for i in range(2000)}
    first = teacher.held_out_ids(queries)
    assert len(set(first)) == 500 and set(first) <= queries.keys()
    assert first == teacher.held_out_ids(dict(reversed(queries.items())))


def test_scores_of_lists_with_different_lengths_survive_the_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = teacher.make_inputs(RUN, QRELS, QUERIES, CORPUS)
    pairs = pair_texts(inputs, QUERIES, CORPUS)
    settings = {"rerankers": {"toy": {}}, "check_dtype": "float32"}
    monkeypatch.setattr(teacher, "config", lambda: settings)
    scores = np.array([ord(q) + int(d.split()[1]) for q, d in pairs], dtype=np.float32)
    rows = np.arange(0, len(pairs), 7)

    def run_import(name: str, values: np.ndarray) -> Path:
        meta = {"config": settings, "git_hash": "a" * 40, "seed": 0, "gpu": "toy", "timing": {}}
        path, target = tmp_path / f"{name}.zip", tmp_path / name
        with zipfile.ZipFile(path, "w") as archive:
            arrays = {"scores_toy.npy": values, "check_toy.npy": np.stack([scores[rows]] * 2)}
            for file_name, array in arrays.items():
                with archive.open(file_name, "w") as file:
                    np.save(file, array)
            archive.writestr(teacher.PAIRS_FILE, json.dumps(inputs))
            archive.writestr("meta.json", json.dumps(meta | {"depth": {"toy": len(pairs)}}))
        size = (len(pairs), len(pairs))
        import_rerankers_v2(
            path, target, settings, inputs, pairs, rows, {}, size, None, teacher.PAIRS_FILE, True
        )
        return target

    loaded = teacher.load_scores(run_import("good", scores[None]))
    assert {q: list(row) for q, row in loaded.items()} == teacher.candidates(RUN, QRELS, CORPUS)
    assert loaded["1"]["d120"] == ord("a") + 120 and loaded["3"]["d007"] == ord("c") + 7
    with pytest.raises(ImportCheckError):
        run_import("one_missing", scores[None, :-1])
    with pytest.raises(ImportCheckError):
        run_import("shuffled", scores[None, ::-1])


def test_thresholds_come_from_labelled_documents_of_held_out_queries() -> None:
    scores = {"1": {"a": 1.0, "b": 3.0, "c": 99.0}, "2": {"a": 50.0, "b": -5.0}}
    qrels = {"1": {"a": 1, "b": 1, "c": 0}, "2": {"a": 1}}
    labelled, unlabelled = teacher.split_by_label(scores, qrels)
    assert labelled == {"1": {"a": 1.0, "b": 3.0}, "2": {"a": 50.0}}
    assert unlabelled == {"1": {"c": 99.0}, "2": {"b": -5.0}}
    assert teacher.filter_thresholds(labelled, ["1"]) == {10: 1.2, 25: 1.5, 50: 2.0, 75: 2.5}


def test_highest_breaks_ties_by_id() -> None:
    run = {"2": {"a": 5.0}, "1": {"b": 5.0, "a": 5.0, "c": 7.0}}
    assert teacher.highest(run, 3) == [("1", "c", 7.0), ("1", "a", 5.0), ("1", "b", 5.0)]
