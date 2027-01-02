"""Turn kaggle/<name>.py into kaggle/<name>.ipynb with the current git hash inside.

Usage: uv run python scripts/build_notebook.py kaggle/01_encode_corpus.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from finrank import embedders, rerank, rerank_v2, student_data, teacher
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.runs import ROOT, git_state

PLACEHOLDER = "__GIT_HASH__"
INPUTS_PLACEHOLDER = "__INPUTS__"  # only in notebooks listed in INPUTS


def reranker_inputs() -> str:
    name, run = rerank.first_stage_run()
    queries = load_queries("dev") | load_queries("test")
    return rerank.pack(rerank.make_inputs(name, run, queries, load_corpus()))


def embedder_inputs() -> str:
    """DEV and TRAIN queries only: v2 does not touch the TEST queries before the final system."""
    inputs = embedders.make_inputs(load_queries("dev"), load_queries("train"), load_corpus())
    return rerank.pack(inputs)


def reranker_v2_inputs() -> str:
    """DEV queries only."""
    return rerank.pack(rerank_v2.notebook_inputs(load_queries("dev"), load_corpus()))


def test_inputs() -> str:
    """TEST queries, only for the frozen system. No labels."""
    return rerank.pack(rerank_v2.frozen_inputs(load_queries("test"), load_corpus()))


def teacher_inputs() -> str:
    """TRAIN queries only. Labels help to choose the documents, but are not in the notebook."""
    inputs = teacher.notebook_inputs(load_qrels("train"), load_queries("train"), load_corpus())
    return rerank.pack(inputs)


def student_inputs() -> str:
    """TRAIN lists with labels and teacher scores, DEV pairs without labels, and the code."""
    return student_data.pack(student_data.make_inputs())


INPUTS = {
    "02_rerank": reranker_inputs,
    "03_embedders": embedder_inputs,
    "04_rerank_v2": reranker_v2_inputs,
    "05_rerank_test": test_inputs,
    "06_teacher_train": teacher_inputs,
    "07_train_students": student_inputs,
}


def build(source: str, git_hash: str, inputs: str = "") -> dict[str, Any]:
    """Cells start with '# %%' (code) or '# %% [markdown]' (text)."""
    if (INPUTS_PLACEHOLDER in source) != bool(inputs):
        raise ValueError(f"{INPUTS_PLACEHOLDER} and inputs must be given together")
    source = source.replace(INPUTS_PLACEHOLDER, inputs)
    if source.count(PLACEHOLDER) != 1:
        raise ValueError(f"expected {PLACEHOLDER} exactly once")
    parts = re.split(r"^# %%(.*)\n", source.replace(PLACEHOLDER, git_hash), flags=re.MULTILINE)
    cells: list[dict[str, Any]] = []
    for number, (kind, body) in enumerate(zip(parts[1::2], parts[2::2], strict=True)):
        text = body.strip()
        cell: dict[str, Any] = {"id": f"cell-{number}", "metadata": {}}
        if "[markdown]" in kind:
            text = re.sub(r"^# ?", "", text, flags=re.MULTILINE)
            cell |= {"cell_type": "markdown"}
        else:
            cell |= {"cell_type": "code", "execution_count": None, "outputs": []}
        cells.append(cell | {"source": text.splitlines(keepends=True)})
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return {
        "cells": cells,
        "metadata": {"kernelspec": kernel, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    path = Path(sys.argv[1]).resolve()
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--", path, "runs", "reports"], cwd=ROOT
    )
    state = git_state()
    if changed or state["code_modified"]:
        sys.exit("Commit code, runs and reports first, so the git hash describes the notebook.")
    output = path.with_suffix(".ipynb")
    source = path.read_text()
    inputs = INPUTS[path.stem]() if path.stem in INPUTS else ""
    output.write_text(json.dumps(build(source, state["git_hash"], inputs), indent=1) + "\n")
    print(f"Wrote {output.relative_to(ROOT)} for commit {state['git_hash']}")


if __name__ == "__main__":
    main()
