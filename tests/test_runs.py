import json
from pathlib import Path

from finrank.runs import load_run, save_run


def test_saved_run_can_be_loaded_again(tmp_path: Path) -> None:
    run = {"q1": {"a": 0.25, "b": 0.75}, "q2": {"c": 1.0}}
    save_run("toy", run, {"k1": 1.2}, seed=0, timing={"search_seconds": 0.1}, folder=tmp_path)
    assert load_run(tmp_path / "toy.trec") == run
    assert (tmp_path / "toy.trec").read_text().startswith("q1 Q0 b 1 0.75 toy\n")
    meta = json.loads((tmp_path / "toy.json").read_text())
    assert {"config", "git_hash", "seed", "timing"} <= meta.keys()
