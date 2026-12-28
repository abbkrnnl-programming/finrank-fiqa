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
