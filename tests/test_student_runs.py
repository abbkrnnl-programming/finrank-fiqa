import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from tiny import save_tiny_model

from finrank import student_data, student_import, students
from finrank import student_runs as runs
from finrank.kaggle_import import ImportCheckError
from finrank.train_student import QueryList


def item(labelled: list[int], negative: list[int], teacher: list[float]) -> QueryList:
    documents = [f"d{i}" for i in range(len(labelled))]
    return QueryList("q", documents, [*map(bool, labelled)], [*map(bool, negative)], teacher)


def test_labels_loss_ignores_documents_removed_by_the_filter() -> None:
    row = item([1, 0, 0, 1], [0, 1, 0, 0], [0.0] * 4)
    loss = runs.labels_loss(torch.tensor([2.0, 1.0, 50.0, 0.0]), row)
    expected = (np.log(1 + np.exp(1 - 2)) + np.log(1 + np.exp(1 - 0))) / 2
    assert float(loss) == pytest.approx(expected)


def test_labels_loss_without_anything_to_compare_is_0_and_has_gradients() -> None:
    scores = torch.tensor([1.0, 2.0], requires_grad=True)
    for row in (item([1, 0], [0, 0], [0.0] * 2), item([0, 0], [1, 1], [0.0] * 2)):
        loss = runs.labels_loss(scores, row)
        loss.backward()
        assert loss.item() == 0.0 and torch.equal(scores.grad, torch.zeros(2))


def test_teacher_loss_is_0_only_for_the_teachers_softmax() -> None:
    row = item([0, 0, 0], [1, 1, 1], [1.0, 2.0, 4.0])
    assert float(runs.teacher_loss(torch.tensor([11.0, 12.0, 14.0]), row)) == pytest.approx(0)
    assert float(runs.teacher_loss(torch.tensor([4.0, 2.0, 1.0]), row)) > 0.5
    scores = torch.tensor([4.0, 2.0, 1.0])
    both = (runs.labels_loss(scores, row) + runs.teacher_loss(scores, row)) / 2
    assert torch.equal(runs.both_loss(scores, row), both)


def held_out(labels: float, teacher: float, both: float, ettin: float) -> dict[str, float]:
    minilm = {"labels": labels, "teacher": teacher, "both": both}
    scores = {runs.run_name(runs.CONTROL, r): s for r, s in minilm.items()}
    return scores | {runs.run_name(runs.FAST, r): ettin for r in runs.RECIPES}


def test_choices_follow_the_plan() -> None:
    teacher_wins = held_out(0.55, 0.60, 0.58, 0.5)
    assert runs.choices(teacher_wins) == {"recipe": "teacher", "finalist": "minilm-l6"}
    ettin, ablation = runs.second_round(teacher_wins)
    assert ettin["recipe"] == "teacher" and ettin["dev"]
    assert (ablation["recipe"], ablation["filter"], ablation["dev"]) == ("both", False, False)
    assert runs.choices(held_out(0.6, 0.6, 0.6, 0.5985))["finalist"] == "ettin-17m"
    assert runs.best_recipe(held_out(0.6, 0.6, 0.6, 0)) == "labels"
    names = [job["name"] for job in runs.third_round(teacher_wins)]
    assert names == ["minilm-l6_teacher_seed1", "minilm-l6_teacher_seed2"]
    assert sorted(runs.dev_runs(teacher_wins)) == [
        "ettin-17m_teacher_seed0",
        "ettin-17m_untrained",
        "minilm-l6_teacher_seed0",
        "minilm-l6_teacher_seed1",
        "minilm-l6_teacher_seed2",
        "minilm-l6_untrained",
    ]


def test_teacher_scores_use_the_mean_and_deviation_of_the_top_20() -> None:
    qwen, dense = {"a": 1.0, "b": 3.0, "c": 9.0}, {"a": 0.5, "b": 0.7, "c": 0.1}
    scores = student_data.teacher_scores(qwen, dense, ["a", "b"])
    assert scores == pytest.approx({"a": -1.0, "b": 1.0, "c": 0.6 * 7 + 0.4 * -5})


def test_training_lists_have_16_documents_and_mark_removed_ones() -> None:
    top = [f"t{i:02}" for i in range(20)]
    low = [f"u{i}" for i in range(5)]
    qwen = {q: {d: float(i) for i, d in enumerate([*top, *low])} for q in ("1", "2")}
    dense = {q: {d: -float(i) for i, d in enumerate([*top, *low])} for q in ("1", "2")}
    qrels = {"1": {"t00": 1, "t19": 1}, "2": dict.fromkeys(top[:12], 1)}
    lists = student_data.training_lists(qwen, dense, {"1": top, "2": top}, qrels, 15.0)
    first, second = lists
    assert len(set(first["documents"])) == len(set(second["documents"])) == 16
    assert sum(first["labelled"]) == 2 and sum(d in low for d in first["documents"]) == 5
    assert sum(second["labelled"]) == 6
    for d, yes, removed in zip(
        first["documents"], first["labelled"], first["removed"], strict=True
    ):
        assert removed == int(not yes and qwen["1"][d] > 15)
    assert lists == student_data.training_lists(qwen, dense, {"1": top, "2": top}, qrels, 15.0)


WORDS = ["stock", "tax", "bond", "loan", "fund", "rate", "cash", "gold"]


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Two tiny students and a few made-up questions."""
    for name in (runs.CONTROL, runs.FAST):
        folder = save_tiny_model(tmp_path / "models" / name, WORDS)
        monkeypatch.setitem(students.MODELS, name, (str(folder), None))
    rng = np.random.default_rng(0)
    corpus = {f"d{i:02}": " ".join(rng.choice(WORDS, 1 + i % 9)) for i in range(40)}
    queries = {f"q{i}": str(rng.choice(WORDS)) for i in range(20)}
    docs = list(corpus)
    lists = [
        {
            "query": f"q{i}",
            "documents": docs[i : i + 16],
            "labelled": [1] + [0] * 15,
            "removed": [0, 1] + [0] * 14,
            "teacher": [3.0] + [0.0] * 15,
        }
        for i in range(10)
    ]
    inputs = {
        "train": lists,
        "held_out": {f"q{i}": docs[i : i + 20] for i in range(10, 15)},
        "held_out_labels": {f"q{i}": {docs[i + 3]: 1} for i in range(10, 15)},
        "dev": {f"q{i}": docs[:25] for i in range(15, 20)},
    }
    return {"inputs": inputs, "queries": queries, "corpus": corpus}


def test_list_scores_keep_the_order_of_the_documents(toy: dict[str, Any]) -> None:
    model = students.load_student(runs.CONTROL)
    model.eval()
    data = toy["inputs"] | {"queries": toy["queries"], "corpus": toy["corpus"]}
    row = runs.make_lists(data, True)[0]
    alone = [model.predict([(row.query, d)], show_progress_bar=False)[0] for d in row.documents]
    assert runs.list_scores(model, row).tolist() == pytest.approx(alone, abs=1e-5)
    assert row.negative == [False, False] + [True] * 14
    assert runs.make_lists(data, False)[0].negative == [False] + [True] * 15


def test_runs_and_import(toy: dict[str, Any], tmp_path: Path) -> None:
    """All jobs of the notebook in this process, then the import, with good and bad zips."""
    inputs, work = toy["inputs"], tmp_path / "work"
    data = inputs | {"queries": toy["queries"], "corpus": toy["corpus"]}
    scores: dict[str, float] = {}
    for next_round in (lambda s: runs.first_round(), runs.second_round, runs.third_round):
        for job in next_round(scores):
            runs.execute(data, job, work / job["name"])
            result = json.loads((work / job["name"] / "result.json").read_text())
            scores[job["name"]] = result["held_out_ndcg@10"]
    best = runs.run_name(runs.CONTROL, runs.best_recipe(scores))
    later = {"student": runs.CONTROL, "recipe": "x", "name": "dev", "weights_from": best}
    runs.execute(data, later, work / "dev")
    (work / "dev" / "dev.npy").rename(work / best / "dev.npy")
    meta = {
        "config": runs.CONFIG,
        "git_hash": "a" * 40,
        "seed": 0,
        "gpu": "toy",
        "timing": {},
        "versions": {},
        "smoke_test": {},
        "inputs_sha256": student_data.inputs_hash(inputs),
        "choices": runs.choices(scores),
    }

    def run_import(name: str, changes: dict[str, bytes]) -> Path:
        (work / "meta.json").write_text(json.dumps(meta))
        files = {n: (work / n).read_bytes() for n in student_import.expected_files(scores)}
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            for file_name, content in (files | changes).items():
                archive.writestr(file_name, content)
        target = tmp_path / name
        student_import.import_students(
            tmp_path / f"{name}.zip",
            target,
            tmp_path / f"{name}_reports",
            inputs,
            toy["queries"],
            toy["corpus"],
        )
        return target

    good = run_import("good", {})
    assert (good / best / "weights.safetensors").exists()
    assert len(list((tmp_path / "good_reports").glob("*.json"))) == len(scores) + 1
    np.save(work / "moved.npy", np.load(work / best / "dev.npy") + 0.1)
    with pytest.raises(ImportCheckError, match="scores differ"):
        run_import("wrong_scores", {f"{best}/dev.npy": (work / "moved.npy").read_bytes()})
    wrong = json.dumps(meta | {"choices": {"recipe": "labels", "finalist": "x"}}).encode()
    with pytest.raises(ImportCheckError, match="choices"):
        run_import("wrong_choice", {"meta.json": wrong})
    with pytest.raises(ImportCheckError, match="unexpected"):
        run_import("unsafe", {"../evil/result.json": b"{}", "x/y.py": b""})
