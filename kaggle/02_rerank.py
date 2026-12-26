# %% [markdown]
# # 02: Score query-document pairs with two cross-encoders
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then choose **Run All**.
#
# Output: `finrank_02_rerank.zip`. Every step stops with an error if a check fails.
# There are no relevance labels here: only query ids, document ids, texts and scores.
# Do not edit this notebook: it is generated from `kaggle/02_rerank.py`.

# %%
import subprocess
import sys

GIT_HASH = "__GIT_HASH__"
SEED = 0
CONFIG = {
    "rerankers": {
        "ms-marco-MiniLM-L-6-v2": {
            "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        },
        "bge-reranker-v2-m3": {
            "model": "BAAI/bge-reranker-v2-m3",
            "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        },
    },
    "max_length": 512,
    "dtype": "float32",
    "score": "raw logit",
}
PACKAGES = [
    "sentence-transformers==6.3.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "huggingface-hub==2.8.0",
]
# PyTorch, NumPy and pyarrow are not reinstalled: they must match Kaggle's own setup.
# Their versions are recorded in meta.json instead.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

# %%
import base64
import gc
import hashlib
import json
import os
import platform
import shutil
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder

STARTED = time.time()
WORK = Path("/kaggle/working")
CHECKPOINTS = WORK / "checkpoints"
OUTPUT = WORK / "finrank_02_rerank.zip"
DEVICE = "cuda"
BATCH_SIZE = 64
CHUNK_SIZE = 4096
CHECK_SIZE = 100
MAX_DIFFERENCE = 0.01

np.random.seed(SEED)
torch.manual_seed(SEED)
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Set Accelerator to 'GPU T4 x2' and choose Run All again.")
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__, "| commit", GIT_HASH)

# %% [markdown]
# ## The pairs to score
# The first stage's top 100 documents for every dev and test query, packed as text.

# %%
PACKED_INPUTS = "__INPUTS__"
inputs = json.loads(zlib.decompress(base64.b64decode(PACKED_INPUTS)))
query_ids, doc_ids = inputs["query_ids"], inputs["doc_ids"]
SHAPE = (len(query_ids), len(doc_ids[0]))
assert all(len(set(row)) == SHAPE[1] for row in doc_ids), "bad candidate lists"
print(f"First stage {inputs['first_stage']}: {SHAPE[0]} queries x {SHAPE[1]} documents")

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


queries, corpus = load_texts("queries"), load_texts("corpus")
used = sorted({doc_id for row in doc_ids for doc_id in row})
assert fingerprint({q: queries[q] for q in query_ids}) == inputs["queries_sha256"]
assert fingerprint({d: corpus[d] for d in used}) == inputs["documents_sha256"]
pairs = [(queries[q], corpus[d]) for q, row in zip(query_ids, doc_ids, strict=True) for d in row]
print("Pairs to score with each model:", len(pairs))


# %%
def load(name: str, device: str) -> CrossEncoder:
    return CrossEncoder(
        CONFIG["rerankers"][name]["model"],
        revision=CONFIG["rerankers"][name]["revision"],
        max_length=CONFIG["max_length"],
        model_kwargs={"dtype": CONFIG["dtype"]},
        activation_fn=torch.nn.Identity(),  # raw scores: a sigmoid would squash them together
        device=device,
    )


def score(model: CrossEncoder, batch: list[tuple[str, str]]) -> np.ndarray:
    scores = model.predict(batch, batch_size=BATCH_SIZE, show_progress_bar=False)
    scores = scores.astype(np.float32)
    assert scores.shape == (len(batch),), scores.shape
    assert np.isfinite(scores).all(), "NaN or infinity in scores"
    return scores


def free_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# %% [markdown]
# ## 100-item check, for both models before any long work
# The GPU must give the same scores as the CPU, and an obviously good answer must beat a bad one.

# %%
QUESTION = "How are stock dividends taxed?"
GOOD = "Dividends are taxed as income. Qualified dividends get the lower capital gains tax rate."
BAD = "Preheat the oven and bake the bread for forty minutes."
rows = np.random.default_rng(SEED).choice(len(pairs), size=CHECK_SIZE, replace=False)
sample = [pairs[i] for i in rows]
check_difference = {}
for name in CONFIG["rerankers"]:
    model = load(name, DEVICE)
    good, bad = score(model, [(QUESTION, GOOD), (QUESTION, BAD)])
    assert good > bad + 1, f"{name}: good answer {good}, bad answer {bad}"
    gpu_scores = score(model, sample)
    del model
    free_memory()
    model = load(name, "cpu")
    difference = float(np.abs(gpu_scores - score(model, sample)).max())
    del model
    free_memory()
    assert difference < MAX_DIFFERENCE, f"{name}: GPU and CPU differ by {difference}"
    check_difference[name] = difference
    print(f"{name}: 100-item check passed, largest difference {difference:.6f}")

# %% [markdown]
# ## Score everything
# Each chunk is saved. If the session stops, choose Run All again and finished chunks are reused.

# %%
CHECKPOINTS.mkdir(exist_ok=True)
settings = json.dumps(
    {
        "git_hash": GIT_HASH,
        "config": CONFIG,
        "chunk": CHUNK_SIZE,
        "inputs": hashlib.sha256(PACKED_INPUTS.encode()).hexdigest(),
    }
)
settings_file = CHECKPOINTS / "settings.json"
if settings_file.exists() and settings_file.read_text() != settings:
    raise RuntimeError("Checkpoints come from another version. Delete the checkpoints folder.")
settings_file.write_text(settings)

all_scores, score_seconds, reused = {}, {}, 0
for name in CONFIG["rerankers"]:
    model = load(name, DEVICE)
    chunks = []
    model_started = time.time()
    for start in range(0, len(pairs), CHUNK_SIZE):
        batch = pairs[start : start + CHUNK_SIZE]
        path = CHECKPOINTS / f"{name}_{start:06d}.npy"
        if path.exists():
            scores = np.load(path)
            assert scores.shape == (len(batch),), f"bad checkpoint {path.name}"
            reused += 1
        else:
            scores = score(model, batch)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.save(file, scores)
            os.replace(temporary, path)  # a half-written checkpoint never gets the final name
        chunks.append(scores)
        done, seconds = start + len(batch), time.time() - model_started
        left = seconds / done * (len(pairs) - done)
        print(f"{name}: {done} / {len(pairs)} pairs, {seconds:.0f} s, about {left:.0f} s left")
    score_seconds[name] = time.time() - model_started
    all_scores[name] = np.concatenate(chunks).reshape(SHAPE)
    assert np.isfinite(all_scores[name]).all()
    del model
    free_memory()

# %%
meta = {
    "config": CONFIG,
    "git_hash": GIT_HASH,
    "seed": SEED,
    "gpu": GPU,
    "timing": {
        "score_seconds": score_seconds,
        "total_seconds": time.time() - STARTED,
        "reused_chunks": reused,
        "note": "Kaggle timing, not a latency result",
    },
    "batch_size": BATCH_SIZE,
    "check_largest_difference": check_difference,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "packages": PACKAGES,
    },
}
with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
    for name, scores in all_scores.items():
        with archive.open(f"scores_{name}.npy", "w") as file:
            np.save(file, scores)
    archive.writestr("pairs.json", json.dumps(inputs))
    archive.writestr("meta.json", json.dumps(meta, indent=2))
with zipfile.ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None, "zip is damaged"
    print("\n".join(archive.namelist()))

# Only the zip is left in the output, so there is one thing to download.
shutil.rmtree(CHECKPOINTS)
print(f"ALL DONE: download {OUTPUT.name} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")
