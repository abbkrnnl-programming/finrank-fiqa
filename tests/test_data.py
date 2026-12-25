import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from finrank import data
from finrank.runs import ROOT


class FakeSplit:
    def qrels_iter(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(query_id="q1", doc_id="d1", relevance=1)]


@pytest.fixture(autouse=True)
def no_real_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data.ir_datasets, "load", lambda name: FakeSplit())


def call_from(file: Path) -> data.Qrels:
    """Call load_qrels('test') from code that belongs to the given file."""
    namespace = {"load_qrels": data.load_qrels}
    exec(compile("result = load_qrels('test')", str(file), "exec"), namespace)
    return namespace["result"]


def test_test_qrels_raise_in_normal_code() -> None:
    with pytest.raises(data.TestQrelsGuardError):
        data.load_qrels("test")


def test_test_qrels_raise_in_tuning_script(monkeypatch: pytest.MonkeyPatch) -> None:
    script = ROOT / "scripts" / "tune_bm25.py"
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script))
    with pytest.raises(data.TestQrelsGuardError):
        call_from(script)


def test_test_qrels_raise_when_tuning_code_runs_inside_eval_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(data.EVAL_TEST_SCRIPT))
    with pytest.raises(data.TestQrelsGuardError):
        call_from(ROOT / "src" / "finrank" / "bm25.py")


def test_test_qrels_load_in_eval_script(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(data.EVAL_TEST_SCRIPT))
    assert call_from(data.EVAL_TEST_SCRIPT) == {"q1": {"d1": 1}}


def test_dev_qrels_load_anywhere() -> None:
    assert data.load_qrels("dev") == {"q1": {"d1": 1}}


def test_only_data_module_reads_labels_directly() -> None:
    """Otherwise code could bypass the guard."""
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
    users = [f.name for f in files if re.search(r"qrels_iter|qrels_dict|\.tsv", f.read_text())]
    assert users == ["data.py"]


def test_empty_documents_are_dropped_in_order() -> None:
    assert list(data.drop_empty({"b": "x", "a": "", "c": " \n", "d": "y"})) == ["b", "d"]


def test_overlapping_splits_raise() -> None:
    data.assert_disjoint({"train": {"1"}, "dev": {"2"}, "test": {"3"}})
    with pytest.raises(ValueError, match="train and test share 1"):
        data.assert_disjoint({"train": {"1"}, "dev": {"2"}, "test": {"1"}})


def test_wrong_dataset_file_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "fiqa.zip").write_bytes(b"not fiqa")
    with pytest.raises(ValueError, match="not the official"):
        data.add_local_dataset(tmp_path / "fiqa.zip")
