"""Check the zip of kaggle/07_train_students.py and copy it into the project.

It holds meta.json and one folder per run: result.json and held_out.npy, and for the runs that are
compared on DEV also dev.npy and weights.safetensors.
"""

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file

from finrank import student_runs as runs
from finrank.kaggle_import import (
    MAX_SCORE_DIFFERENCE,
    SAMPLE_SIZE,
    check_meta,
    check_scores,
    copy_to,
    require,
    unpacked,
)
from finrank.runs import ROOT
from finrank.student_data import inputs_hash
from finrank.students import load_student

ARTIFACT_DIR = ROOT / "artifacts" / "students"
SEED = 0


def planned_runs(held_out: dict[str, float]) -> dict[str, runs.Spec]:
    """Every run that must be in the zip, by the rules of the plan."""
    jobs = [*runs.first_round(), *runs.second_round(held_out), *runs.third_round(held_out)]
    return {job["name"]: job for job in jobs}


def expected_files(held_out: dict[str, float]) -> list[str]:
    files = ["meta.json"]
    for name, job in planned_runs(held_out).items():
        files += [f"{name}/result.json", f"{name}/held_out.npy"]
        if name in runs.dev_runs(held_out):
            files += [f"{name}/dev.npy"] + [f"{name}/weights.safetensors"] * bool(job["recipe"])
    return sorted(files)


def check_result(name: str, result: dict[str, Any], job: runs.Spec, lists: int) -> None:
    require(result["spec"] == job, f"{name}: the run is {result['spec']}, expected {job}")
    if job["recipe"]:
        expected = vars(runs.train_config(lists, job["seed"]))
        require(result["train_config"] == expected, f"{name}: other training settings")
        losses = [row["loss"] for row in result["history"] if "loss" in row]
        require(bool(losses) and bool(np.isfinite(losses).all()), f"{name}: bad losses")


def rescore(folder: Path, job: runs.Spec, data: dict[str, Any], scores: np.ndarray) -> float:
    """Load the model on this Mac and score random DEV pairs again. The largest difference."""
    model = load_student(job["student"])
    if job["recipe"]:
        model.load_state_dict(load_file(folder / "weights.safetensors"))
    model.eval()
    size = min(SAMPLE_SIZE, scores.size)
    chosen = np.random.default_rng(SEED).choice(scores.size, size=size, replace=False)
    pairs = [(q, d) for q, documents in data["dev"].items() for d in documents]
    sample = {str(i): [pairs[i][1]] for i in chosen}
    texts = {str(i): data["queries"][pairs[i][0]] for i in chosen}
    local = runs.score_rows(model, {"queries": texts, "corpus": data["corpus"]}, sample)
    return float(np.abs(local.reshape(-1) - scores.reshape(-1)[chosen]).max())


def import_students(
    zip_path: Path,
    target: Path,
    reports: Path,
    inputs: dict[str, Any],
    queries: dict[str, str],
    corpus: dict[str, str],
) -> dict[str, Any]:
    """Run every check, then copy the files and write one report per run."""
    require(not target.exists(), f"{target} already exists")
    data = inputs | {"queries": queries, "corpus": corpus}

    def check_paths(found: list[str]) -> None:
        """The exact list depends on the scores. First make sure that unpacking is harmless."""
        allowed = ("result.json", "held_out.npy", "dev.npy", "weights.safetensors")
        for name in found:
            folder, _, file_name = name.partition("/")
            safe = folder not in ("", ".", "..") and file_name in allowed
            require(name == "meta.json" or safe, f"unexpected file in zip: {name}")

    with unpacked(zip_path, check_paths) as folder:
        meta = json.loads((folder / "meta.json").read_text())
        check_meta(meta, runs.CONFIG)
        require(meta["inputs_sha256"] == inputs_hash(inputs), "trained on other lists")
        names = sorted(path.parent.name for path in folder.glob("*/result.json"))
        held_out, results = {}, {}
        for name in names:
            results[name] = json.loads((folder / name / "result.json").read_text())
            scores = np.load(folder / name / "held_out.npy", allow_pickle=False)
            depth = len(next(iter(inputs["held_out"].values())))
            check_scores(name, scores, (len(inputs["held_out"]), depth))
            held_out[name] = runs.mean_ndcg(scores, inputs["held_out"], inputs["held_out_labels"])
            reported = results[name]["held_out_ndcg@10"]
            require(abs(held_out[name] - reported) < 1e-9, f"{name}: nDCG@10 is not {reported}")
        first = {job["name"] for job in runs.first_round()}
        require(first <= held_out.keys(), f"runs are missing: {sorted(first - held_out.keys())}")
        fast = runs.run_name(runs.FAST, runs.best_recipe(held_out))
        require(fast in held_out, f"run is missing: {fast}")
        with zipfile.ZipFile(zip_path) as archive:
            found = sorted(archive.namelist())
        require(found == expected_files(held_out), f"zip holds {found}")
        require(meta["choices"] == runs.choices(held_out), "the choices do not follow the plan")
        jobs = planned_runs(held_out)
        for name, job in jobs.items():
            check_result(name, results[name], job, len(inputs["train"]))
        differences = {}
        for name in runs.dev_runs(held_out):  # last, because it is the slow check
            scores = np.load(folder / name / "dev.npy", allow_pickle=False)
            depth = len(next(iter(inputs["dev"].values())))
            check_scores(name, scores, (len(inputs["dev"]), depth))
            differences[name] = rescore(folder / name, jobs[name], data, scores)
            limit = MAX_SCORE_DIFFERENCE
            require(differences[name] < limit, f"{name}: scores differ by {differences[name]}")
        copy_to(folder, target)
    reports.mkdir(exist_ok=True)
    origin = {key: meta[key] for key in ("git_hash", "gpu", "versions")}
    for name, result in results.items():
        extra = {"largest_difference_on_this_mac": differences.get(name)}
        report = result | extra | origin
        (reports / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    summary = {"choices": meta["choices"], "held_out_ndcg@10": held_out, "rescored": differences}
    (reports / "summary.json").write_text(
        json.dumps(summary | {k: meta[k] for k in ("smoke_test", "timing", "git_hash")}, indent=1)
        + "\n"
    )
    return summary
