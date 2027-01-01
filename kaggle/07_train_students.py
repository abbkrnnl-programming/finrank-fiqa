# %% [markdown]
# # 07: Train the v3 students
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then choose
# **Save Version > Save & Run All (Commit)**, or **Run All**.
#
# Two small rerankers learn from the labels and teacher scores of 5,000 TRAIN questions. 500 other
# TRAIN questions choose the recipe and the finalist. DEV questions are only scored, and their
# labels are not in this notebook. There is nothing from TEST.
#
# Output: `finrank_07_students.zip`. A smoke test runs first, and the notebook stops if it fails.
# Do not edit this notebook: it is generated from `kaggle/07_train_students.py`.
# **Keep it private:** it holds FiQA labels and teacher scores, which are not published.

# %%
import subprocess
import sys

GIT_HASH = "__GIT_HASH__"
PACKAGES = [
    "sentence-transformers==6.3.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "huggingface-hub==2.8.0",
    "accelerate==1.16.0",
]
# PyTorch, NumPy and pyarrow are not reinstalled: they must match Kaggle's own setup.
# Their versions are recorded in meta.json instead.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

# %%
import base64
import hashlib
import json
import lzma
import os
import platform
import queue
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet
import torch
from huggingface_hub import hf_hub_download

STARTED = time.time()
WORK = Path("/kaggle/working")
CHECKPOINTS = WORK / "checkpoints"
OUTPUT = WORK / "finrank_07_students.zip"
DEVICES = ["0", "1"]
MAX_HOURS = 6

if torch.cuda.device_count() != 2:
    raise SystemExit("Two GPUs are needed. Set Accelerator to 'GPU T4 x2' and run again.")
GPU = " + ".join(torch.cuda.get_device_name(i) for i in range(2))
print("GPU:", GPU, "| torch", torch.__version__, "| commit", GIT_HASH)

# %% [markdown]
# ## Lists and code
# The training lists, and the project's own files for training (`train_student.py`,
# `student_runs.py` and three small ones) from the commit above. Checkpoints of another version are
# refused.

# %%
PACKED_INPUTS = "__INPUTS__"
packed = json.loads(lzma.decompress(base64.b64decode(PACKED_INPUTS)))
inputs, code = packed["inputs"], packed["code"]

CHECKPOINTS.mkdir(exist_ok=True)
version = json.dumps(
    {"git_hash": GIT_HASH, "inputs": hashlib.sha256(PACKED_INPUTS.encode()).hexdigest()}
)
version_file = CHECKPOINTS / "version.json"
if version_file.exists() and version_file.read_text() != version:
    raise RuntimeError("Checkpoints come from another version. Delete the checkpoints folder.")
version_file.write_text(version)

CODE = CHECKPOINTS / "code"
(CODE / "finrank").mkdir(parents=True, exist_ok=True)
for file_name, text in code.items():
    (CODE / "finrank" / file_name).write_text(text)
sys.path.insert(0, str(CODE))
from finrank import student_runs as runs

print(len(inputs["train"]), "training lists,", len(inputs["held_out"]), "held-out questions")
print(json.dumps(runs.CONFIG))

# %% [markdown]
# ## The texts
# This copy of FiQA holds only documents and queries, no labels. Checksums prove that the
# texts are the same as in the project.

# %%
DATA_REPO = "BeIR/fiqa"
DATA_REVISION = "979c07a7cb5ccc6ca009792241fa1250b98055dd"


def load_texts(name: str) -> dict[str, str]:
    path = hf_hub_download(
        DATA_REPO,
        f"{name}/{name}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATA_REVISION,
    )
    table = pyarrow.parquet.read_table(path, columns=["_id", "text"])
    return dict(zip(table["_id"].to_pylist(), table["text"].to_pylist(), strict=True))


def fingerprint(texts: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for text_id, text in texts.items():
        digest.update(f"{text_id}\0{text}\0".encode())
    return digest.hexdigest()


rows = {row["query"]: row["documents"] for row in inputs["train"]}
rows |= inputs["held_out"] | inputs["dev"]
queries, corpus = load_texts("queries"), load_texts("corpus")
queries = {q: queries[q] for q in sorted(rows)}
corpus = {d: corpus[d] for d in sorted({d for row in rows.values() for d in row})}
assert fingerprint(queries) == inputs["queries_sha256"]
assert fingerprint(corpus) == inputs["documents_sha256"]
data = inputs | {"queries": queries, "corpus": corpus}
DATA_FILE = CHECKPOINTS / "data.json"
DATA_FILE.write_text(json.dumps(data))

# %% [markdown]
# ## Running jobs
# Every job is its own process on its own GPU. A finished job has a `result.json` and is not run
# again: if an interactive session stops, choose Run All again.

# %%
reused = []


def run_job(job: dict, device: str) -> dict:
    name = job["name"]
    folder = CHECKPOINTS / name
    result_file, spec_file = folder / "result.json", CHECKPOINTS / f"{name}.json"
    if result_file.exists():
        reused.append(name)
        print(f"[{name}] already finished", flush=True)
        return json.loads(result_file.read_text())
    shutil.rmtree(folder, ignore_errors=True)  # an unfinished run starts again
    spec_file.write_text(json.dumps(job))
    command = [sys.executable, "-m", "finrank.student_runs", DATA_FILE, spec_file, folder]
    settings = {"CUDA_VISIBLE_DEVICES": device, "PYTHONPATH": str(CODE)}
    settings |= {"TOKENIZERS_PARALLELISM": "true", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    started = time.time()
    process = subprocess.Popen(
        [str(part) for part in command],
        env=os.environ | settings,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = []
    for line in process.stdout:
        lines.append(line)
        if line.startswith("step "):
            print(f"[{name}] {line.rstrip()} ({time.time() - started:.0f} s)", flush=True)
    if process.wait():
        raise RuntimeError(f"{name} failed:\n" + "".join(lines[-40:]))
    print(f"[{name}] finished in {time.time() - started:.0f} s", flush=True)
    return json.loads(result_file.read_text())


def run_jobs(jobs: list[dict]) -> dict[str, dict]:
    """At most one job per GPU at a time. All finish before an error is raised."""
    free = queue.Queue()
    for device in DEVICES:
        free.put(device)

    def work(job: dict) -> dict:
        device = free.get()
        try:
            return run_job(job, device)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(DEVICES)) as pool:
        running = {job["name"]: pool.submit(work, job) for job in jobs}
    return {name: job.result() for name, job in running.items()}


# %% [markdown]
# ## Smoke test
# For both students: a good answer beats a bad one, float16 agrees with float32, the longest list
# fits in memory, the loss falls on 16 lists, and the whole notebook takes less than 6 hours.

# %%
smoke = {}
for name, result in run_jobs(
    [{"name": f"smoke_{s}", "smoke": s} for s in (runs.CONTROL, runs.FAST)]
).items():
    smoke[name.removeprefix("smoke_")] = result
    print(name, "passed:", json.dumps(result))
hours = runs.estimated_hours(smoke, data)
print(f"ESTIMATED TOTAL: {hours:.1f} hours after the smoke test")
assert hours < MAX_HOURS, "too long, nothing was trained"

# %% [markdown]
# ## Train
# Round 1: three recipes with MiniLM. Round 2: the best recipe with Ettin, and MiniLM without the
# filter. Round 3: two more seeds for the finalist. All choices use the held-out TRAIN questions.

# %%
results, held_out = {}, {}


def run_round(jobs: list[dict]) -> None:
    results.update(run_jobs(jobs))
    held_out.update({name: results[name]["held_out_ndcg@10"] for name in results})
    for job in jobs:
        print(f"{job['name']}: held-out nDCG@10 {held_out[job['name']]:.4f}")


run_round(runs.first_round())
print("BEST RECIPE:", runs.best_recipe(held_out))
run_round(runs.second_round(held_out))
print("FINALIST:", runs.finalist(held_out))
run_round(runs.third_round(held_out))

# The best MiniLM run was not known during round 1, so its DEV scores come last.
best = runs.run_name(runs.CONTROL, runs.best_recipe(held_out))
dev_job = runs.spec(runs.CONTROL, runs.best_recipe(held_out), dev=True)
run_jobs([dev_job | {"name": "dev_scores", "weights_from": best}])
shutil.copy(CHECKPOINTS / "dev_scores" / "dev.npy", CHECKPOINTS / best / "dev.npy")

# %%
meta = {
    "config": runs.CONFIG,
    "git_hash": GIT_HASH,
    "seed": 0,
    "gpu": GPU,
    "inputs_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    "choices": runs.choices(held_out),
    "smoke_test": smoke | {"estimated_hours": hours},
    "timing": {
        "run_seconds": {name: result["seconds"] for name, result in results.items()},
        "total_seconds": time.time() - STARTED,
        "reused_runs": reused,
        "note": "Kaggle timing, not a latency result",
    },
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "packages": PACKAGES,
    },
}
partial = OUTPUT.with_suffix(".partial")
with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("meta.json", json.dumps(meta, indent=2))
    scored_on_dev = runs.dev_runs(held_out)
    for name, result in results.items():
        files = ["result.json", "held_out.npy"]
        if name in scored_on_dev:
            files += ["dev.npy"] + ["weights.safetensors"] * bool(result["spec"]["recipe"])
        for file_name in files:
            archive.write(CHECKPOINTS / name / file_name, f"{name}/{file_name}")
with zipfile.ZipFile(partial) as archive:
    assert archive.testzip() is None, "zip is damaged"
    print("\n".join(archive.namelist()))
os.replace(partial, OUTPUT)

# Download only the zip. The checkpoints stay, so this cell can be run again.
print(f"ALL DONE: download {OUTPUT.name} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")
