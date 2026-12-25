"""The notebook is self-contained, so check that its copied constants match the project."""

import ast
import json
import sys
import tomllib
from typing import Any

import pytest

from finrank import data, dense
from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import build  # noqa: E402

SOURCE = (ROOT / "kaggle" / "01_encode_corpus.py").read_text()


def constant(name: str) -> Any:  # noqa: ANN401
    for node in ast.parse(SOURCE).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_constants_match_the_project() -> None:
    assert constant("CONFIG") == dense.DOC_CONFIG
    assert constant("DATA_MD5") == data.FIQA_MD5


def test_package_versions_match_the_lock_file() -> None:
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    locked = {f"{package['name']}=={package.get('version')}" for package in packages}
    assert set(constant("PACKAGES")) <= locked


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
