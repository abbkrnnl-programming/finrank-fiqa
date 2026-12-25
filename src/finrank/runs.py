"""Save and load runs: a TREC file plus a JSON describing how it was made."""

import json
import subprocess
from pathlib import Path
from typing import Any

from finrank.evaluate import Run, rank_documents

ROOT = Path(__file__).resolve().parents[2]
CODE_PATHS = ("src", "scripts", "pyproject.toml", "uv.lock")


def git_state() -> dict[str, Any]:
    """Current commit, and whether the code differs from it."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {
        "git_hash": git("rev-parse", "HEAD"),
        "code_modified": bool(git("status", "--porcelain", "--", *CODE_PATHS)),
    }


def save_run(
    system: str,
    run: Run,
    config: dict[str, Any],
    seed: int | None,
    timing: dict[str, float],
    folder: Path = ROOT / "runs",
) -> None:
    lines = [
        f"{query_id} Q0 {doc_id} {rank} {scores[doc_id]:.9g} {system}\n"
        for query_id, scores in run.items()
        for rank, doc_id in enumerate(rank_documents(scores), start=1)
    ]
    (folder / f"{system}.trec").write_text("".join(lines))
    meta = {"system": system, "config": config, "seed": seed, "timing": timing} | git_state()
    (folder / f"{system}.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_run(path: Path) -> Run:
    run: Run = {}
    for line in path.read_text().splitlines():
        query_id, _, doc_id, _, score, _ = line.split()
        run.setdefault(query_id, {})[doc_id] = float(score)
    return run
