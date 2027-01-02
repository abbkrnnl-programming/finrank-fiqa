import json
import subprocess
import sys
from pathlib import Path

import pytest

from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import eval_test  # noqa: E402


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "reports").mkdir()
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    monkeypatch.setattr(eval_test, "ROOT", tmp_path)
    monkeypatch.setattr(eval_test, "load_corpus", lambda: pytest.fail("must stop before loading"))
    monkeypatch.setattr(eval_test, "git_state", lambda: {"code_modified": False})
    return tmp_path


def test_the_comparison_is_not_repeated(project: Path) -> None:
    (project / "reports" / "test_comparison.json").write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        eval_test.main()


def test_an_uncommitted_choice_is_refused(project: Path) -> None:
    (project / "reports" / "final_choice.json").write_text("{}")
    with pytest.raises(SystemExit, match="Commit reports/final_choice"):
        eval_test.main()


def test_dense_is_not_a_new_system(monkeypatch: pytest.MonkeyPatch, project: Path) -> None:
    choice = {"best_quality": "bge-m3@20", "best_under_500ms": "bge-small"}
    (project / "reports" / "final_choice.json").write_text(json.dumps(choice))
    monkeypatch.setattr(eval_test.subprocess, "check_output", lambda *args, **kwargs: b"")
    assert eval_test.chosen_systems() == ["bge-m3@20"]


def test_compare_with_dense_counts_wins_and_skips_recall_for_rerankers() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"a": 1}}
    dense = {"q1": {"b": 2.0, "a": 1.0}, "q2": {"a": 1.0}}
    better = {"q1": {"a": 2.0, "b": 1.0}, "q2": {"a": 1.0}}
    rows = eval_test.compare_with_dense({"bge-small": dense, "x": better, "rrf": dense}, qrels)
    assert (rows["x ndcg@10"]["wins"], rows["x ndcg@10"]["losses"]) == (1, 0)
    assert "x recall@100" not in rows
    assert rows["rrf recall@100"]["difference"] == 0
    assert not rows["rrf ndcg@10"]["significant"]
    json.dumps(rows)  # numpy numbers would fail here


def test_v2_is_not_repeated_and_needs_a_committed_plan(project: Path) -> None:
    reports = project / "reports"
    (reports / "v2_final.json").write_text("{}")
    with pytest.raises(SystemExit, match="Commit reports/v2_final.json"):
        eval_test.main_v2()
    # A missing plan must stop it too.
    subprocess.run(["git", "add", "."], cwd=project, check=True)
    author = ["-c", "user.name=toy", "-c", "user.email=toy@example.com"]
    subprocess.run(["git", *author, "commit", "-qm", "toy"], cwd=project, check=True)
    with pytest.raises(SystemExit, match="Commit reports/v2_test_plan.md"):
        eval_test.main_v2()
    (reports / "v2_test_comparison.json").write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        eval_test.main_v2()


def test_v2_runs_the_seven_planned_tests() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"a": 1}}
    bad = {"q1": {"b": 2.0, "a": 1.0}, "q2": {"a": 1.0}}
    good = {"q1": {"a": 2.0, "b": 1.0}, "q2": {"a": 1.0}}
    runs = {"fast": bad, "best": good, "bge-small": bad, "bge-m3@100": bad}
    rows = eval_test.compare_v2(runs, qrels, "fast", "best")
    assert len(rows) == 7
    assert rows["best vs fast ndcg@10"]["wins"] == 1
    assert rows["fast vs bge-small recall@100"]["difference"] == 0
    assert "best vs fast recall@100" not in rows


def test_v3_is_not_repeated_and_needs_a_committed_plan(project: Path) -> None:
    reports = project / "reports"
    (reports / "v3_final.json").write_text("{}")
    with pytest.raises(SystemExit, match="Commit reports/v3_final.json"):
        eval_test.main_v3()
    (reports / "v3_test_comparison.json").write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        eval_test.main_v3()


def test_v3_runs_the_four_planned_tests_on_the_mean_of_the_seeds() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"a": 1}}
    bad = {"q1": {"b": 2.0, "a": 1.0}, "q2": {"a": 1.0}}
    good = {"q1": {"a": 2.0, "b": 1.0}, "q2": {"a": 1.0}}
    runs = {"trained": [good, bad], "untrained": [good], "denseon": [bad]}
    systems, rows = eval_test.compare_v3(runs, qrels)
    assert len(rows) == 4
    assert systems["trained"]["metrics"]["mrr@10"] == pytest.approx(0.875)
    assert rows["trained vs denseon mrr@10"]["difference"] == pytest.approx(0.125)
    assert rows["trained vs untrained mrr@10"]["difference"] == pytest.approx(-0.125)
    json.dumps([systems, rows])


def test_v3_frozen_weights_are_the_ones_chosen_on_dev() -> None:
    final = json.loads((ROOT / "reports" / "v3_final.json").read_text())
    dev = json.loads((ROOT / "reports" / "v3_dev.json").read_text())
    assert dev["chosen"] == f"blended@{final['depth']}"
    for group in ("trained", "untrained"):
        row = dev["systems"][f"{final['model']} {group}, blended@{final['depth']}"]
        assert final[group]["weight"] == row["weight_on_all_dev"]
