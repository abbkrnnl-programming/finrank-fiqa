"""Turn kaggle/<name>.py into kaggle/<name>.ipynb with the current git hash inside.

Usage: uv run python scripts/build_notebook.py kaggle/01_encode_corpus.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from finrank.runs import ROOT, git_state

PLACEHOLDER = "__GIT_HASH__"


def build(source: str, git_hash: str) -> dict[str, Any]:
    """Cells start with '# %%' (code) or '# %% [markdown]' (text)."""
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
    changed = subprocess.check_output(["git", "status", "--porcelain", "--", path], cwd=ROOT)
    state = git_state()
    if changed or state["code_modified"]:
        sys.exit("Commit your code first, so the git hash describes what the notebook runs.")
    output = path.with_suffix(".ipynb")
    output.write_text(json.dumps(build(path.read_text(), state["git_hash"]), indent=1) + "\n")
    print(f"Wrote {output.relative_to(ROOT)} for commit {state['git_hash']}")


if __name__ == "__main__":
    main()
