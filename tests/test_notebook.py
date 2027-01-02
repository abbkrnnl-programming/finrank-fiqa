"""The notebook is self-contained, so check that its copied constants match the project."""

import ast
import json
import platform
import shutil
import sys
import time
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from finrank import data, dense, embedders, rerank, rerank_v2, teacher
from finrank.kaggle_import import MAX_PRECISION_DIFFERENCE, MIN_CORRELATION
from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build  # noqa: E402

SOURCE = (ROOT / "kaggle" / "01_encode_corpus.py").read_text()
RERANK_SOURCE = (ROOT / "kaggle" / "02_rerank.py").read_text()
EMBEDDERS_SOURCE = (ROOT / "kaggle" / "03_embedders.py").read_text()
RERANK_V2_SOURCE = (ROOT / "kaggle" / "04_rerank_v2.py").read_text()
TEST_SOURCE = (ROOT / "kaggle" / "05_rerank_test.py").read_text()
TEACHER_SOURCE = (ROOT / "kaggle" / "06_teacher_train.py").read_text()
STUDENTS_SOURCE = (ROOT / "kaggle" / "07_train_students.py").read_text()


def constant(name: str, source: str = SOURCE) -> Any:  # noqa: ANN401
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_constants_match_the_project() -> None:
    assert constant("CONFIG") == dense.DOC_CONFIG
    assert constant("DATA_MD5") == data.FIQA_MD5
    assert constant("CONFIG", RERANK_SOURCE) == rerank.CONFIG
    assert constant("CONFIG", EMBEDDERS_SOURCE) == embedders.CONFIG
    assert constant("CONFIG", RERANK_V2_SOURCE) == rerank_v2.CONFIG
    assert constant("SMALL_DEPTH", RERANK_V2_SOURCE) == rerank_v2.SMALL_DEPTH
    for source in (RERANK_V2_SOURCE, TEST_SOURCE, TEACHER_SOURCE):
        assert constant("SEED", source) == rerank_v2.SEED
        assert constant("CHECK_SIZE", source) == rerank_v2.CHECK_SIZE
        assert constant("MAX_DIFFERENCE", source) == MAX_PRECISION_DIFFERENCE
        assert constant("MIN_CORRELATION", source) == MIN_CORRELATION


def test_test_notebook_scores_only_the_frozen_system() -> None:
    config = constant("CONFIG", TEST_SOURCE)
    assert config == rerank_v2.frozen_config()
    assert list(config["rerankers"]) == rerank_v2.final_system()["rerankers"]


def test_teacher_notebook_uses_the_v2_settings() -> None:
    assert constant("CONFIG", TEACHER_SOURCE) == teacher.config()
    assert constant("PACKAGES", TEACHER_SOURCE) == constant("PACKAGES", TEST_SOURCE)
    assert f'"{teacher.PAIRS_FILE}"' in TEACHER_SOURCE


def test_training_notebook_is_valid_and_holds_no_dev_or_test_labels() -> None:
    """It needs the TRAIN labels, so its .ipynb must never get into git."""
    notebook = build(STUDENTS_SOURCE, "a" * 40, "PACKED")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    assert constant("PACKAGES", STUDENTS_SOURCE) == constant("PACKAGES", TEST_SOURCE)
    assert "qrels" not in STUDENTS_SOURCE and "fiqa.zip" not in STUDENTS_SOURCE
    assert "kaggle/07_train_students.ipynb" in (ROOT / ".gitignore").read_text().splitlines()


def test_package_versions_match_the_lock_file() -> None:
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    locked = {f"{package['name']}=={package.get('version')}" for package in packages}
    assert set(constant("PACKAGES")) <= locked
    assert set(constant("PACKAGES", RERANK_SOURCE)) <= locked
    assert set(constant("PACKAGES", EMBEDDERS_SOURCE)) <= locked
    assert set(constant("PACKAGES", RERANK_V2_SOURCE)) <= locked
    assert constant("PACKAGES", TEST_SOURCE) == constant("PACKAGES", RERANK_V2_SOURCE)


def test_build_sets_the_hash_and_makes_valid_cells() -> None:
    notebook = json.loads(json.dumps(build(SOURCE, "a" * 40)))
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code:
        ast.parse(cell)
    assert f'GIT_HASH = "{"a" * 40}"' in code[0]
    assert "# 01: Encode" in notebook["cells"][0]["source"][0]


def test_build_needs_the_placeholder() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        build("# %%\nx = 1\n", "a" * 40)


@pytest.mark.parametrize(
    "source", [RERANK_SOURCE, EMBEDDERS_SOURCE, RERANK_V2_SOURCE, TEST_SOURCE, TEACHER_SOURCE]
)
def test_notebook_gets_its_inputs_and_no_labels(source: str) -> None:
    notebook = build(source, "a" * 40, "PACKED")
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code:
        ast.parse(cell)
    assert any('PACKED_INPUTS = "PACKED"' in cell for cell in code)
    assert "qrels" not in source
    assert "fiqa.zip" not in source  # the official zip also holds the labels


def test_missing_inputs_are_an_error() -> None:
    with pytest.raises(ValueError, match="together"):
        build(RERANK_SOURCE, "a" * 40)


@pytest.mark.parametrize(
    ("source", "pairs_file"),
    [
        (RERANK_V2_SOURCE, "pairs_v2.json"),
        (TEST_SOURCE, "pairs_v2_test.json"),
        (TEACHER_SOURCE, "pairs_v3_train.json"),
    ],
)
def test_last_cell_can_be_run_twice(tmp_path: Path, source: str, pairs_file: str) -> None:
    """Deleting the checkpoints must not fail when they are already gone."""
    checkpoints, output = tmp_path / "checkpoints", tmp_path / "scores.zip"
    checkpoints.mkdir()
    (checkpoints / "part.npy").touch()
    module = SimpleNamespace(__version__="0")
    names: dict[str, Any] = {
        "json": json,
        "np": np,
        "platform": platform,
        "shutil": shutil,
        "time": time,
        "zipfile": zipfile,
        "torch": module,
        "pyarrow": module,
        "STARTED": 0.0,
        "CHECKPOINTS": checkpoints,
        "OUTPUT": output,
        "all_scores": {"toy": np.zeros((2, 3), dtype=np.float32)},
        "check_scores": {"toy": np.zeros((2, 100), dtype=np.float32)},
    }
    only_recorded = "CONFIG GIT_HASH SEED GPU PACKAGES inputs depths score_seconds reused checks"
    names |= dict.fromkeys([*only_recorded.split(), "rescored"], 0)
    names |= {"CONFIG": {"rerankers": ["toy"]}, "pairs": []}
    last_cell = source.split("# %%\n")[-1]
    for _ in range(2):
        exec(last_cell, dict(names))
        assert not checkpoints.exists()
        with zipfile.ZipFile(output) as archive:
            assert sorted(archive.namelist()) == [
                "check_toy.npy",
                "meta.json",
                pairs_file,
                "scores_toy.npy",
            ]
