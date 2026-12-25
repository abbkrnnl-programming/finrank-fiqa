# %% [markdown]
# # 01: Encode the FiQA corpus with bge-small-en-v1.5
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then choose **Run All**.
#
# Output: `finrank_01_encode_corpus.zip`. Every step stops with an error if a check fails.
# Do not edit this notebook: it is generated from `kaggle/01_encode_corpus.py`.

# %%
import subprocess
import sys

GIT_HASH = "__GIT_HASH__"
SEED = 0
CONFIG = {
    "model": "BAAI/bge-small-en-v1.5",
    "model_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "max_seq_length": 512,
    "doc_prefix": "",
    "dim": 384,
}
PACKAGES = [
    "sentence-transformers==6.3.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "huggingface-hub==2.8.0",
]
# PyTorch and NumPy are not reinstalled: they must match Kaggle's GPU driver.
# Their versions are recorded in meta.json instead.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

# %%
import hashlib
import json
import os
import platform
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

STARTED = time.time()
WORK = Path("/kaggle/working")
CHECKPOINTS = WORK / "checkpoints"
OUTPUT = WORK / "finrank_01_encode_corpus.zip"
DEVICE = "cuda"
BATCH_SIZE = 128
CHUNK_SIZE = 4096
CHECK_SIZE = 100

np.random.seed(SEED)
torch.manual_seed(SEED)
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Set Accelerator to 'GPU T4 x2' and choose Run All again.")
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__, "| commit", GIT_HASH)

# %%
DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
DATA_MD5 = "17918ed23cd04fb15047f73e6c3bd9d9"
EXPECTED_DOCUMENTS = 57_638
EXPECTED_EMPTY = 38
DATA_ZIP = WORK / "fiqa.zip"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


for attempt in range(1, 6):
    if DATA_ZIP.exists() and md5(DATA_ZIP) == DATA_MD5:
        break
    try:
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            DATA_ZIP.write_bytes(response.read())
    except OSError as error:
        print(f"Download attempt {attempt} failed: {error}")
        time.sleep(10)
else:
    raise RuntimeError("Could not download fiqa.zip with the expected checksum")

with zipfile.ZipFile(DATA_ZIP) as archive, archive.open("fiqa/corpus.jsonl") as lines:
    documents = [json.loads(line) for line in lines]
kept = [doc for doc in documents if doc["text"].strip()]
assert len(documents) == EXPECTED_DOCUMENTS, len(documents)
assert len(documents) - len(kept) == EXPECTED_EMPTY, len(documents) - len(kept)
ids = [doc["_id"] for doc in kept]
texts = [CONFIG["doc_prefix"] + doc["text"] for doc in kept]
assert len(set(ids)) == len(ids), "duplicate document ids"
print("Documents to encode:", len(texts))

# %%
MODEL_DIR = WORK / "model"
snapshot_download(
    CONFIG["model"],
    revision=CONFIG["model_revision"],
    local_dir=MODEL_DIR,
    allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
)


def load(device: str) -> SentenceTransformer:
    loaded = SentenceTransformer(str(MODEL_DIR), device=device)
    loaded.max_seq_length = CONFIG["max_seq_length"]
    return loaded


def encode(encoder: SentenceTransformer, batch: list[str]) -> np.ndarray:
    vectors = encoder.encode(
        batch,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


def check(vectors: np.ndarray, rows: int) -> None:
    assert vectors.shape == (rows, CONFIG["dim"]), vectors.shape
    assert np.isfinite(vectors).all(), "NaN or infinity in vectors"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3), "not normalized"


model = load(DEVICE)

# %% [markdown]
# ## 100-item check
# The GPU must give the same vectors as the CPU. If not, the notebook stops here.

# %%
sample = texts[:CHECK_SIZE]
gpu_vectors = encode(model, sample)
cpu_vectors = encode(load("cpu"), sample)
check(gpu_vectors, CHECK_SIZE)
check(cpu_vectors, CHECK_SIZE)
lowest = float((gpu_vectors * cpu_vectors).sum(axis=1).min())
assert lowest > 0.999, f"GPU and CPU disagree: lowest cosine {lowest}"
print(f"100-item check passed, lowest cosine {lowest:.6f}")

# %% [markdown]
# ## Encode everything
# Each chunk is saved. If the session stops, choose Run All again and finished chunks are reused.

# %%
CHECKPOINTS.mkdir(exist_ok=True)
settings = json.dumps({"git_hash": GIT_HASH, "config": CONFIG, "chunk": CHUNK_SIZE})
settings_file = CHECKPOINTS / "settings.json"
if settings_file.exists() and settings_file.read_text() != settings:
    raise RuntimeError("Checkpoints come from another version. Delete the checkpoints folder.")
settings_file.write_text(settings)

chunks = []
reused = 0
encode_started = time.time()
for start in range(0, len(texts), CHUNK_SIZE):
    batch = texts[start : start + CHUNK_SIZE]
    path = CHECKPOINTS / f"chunk_{start:06d}.npy"
    if path.exists():
        vectors = np.load(path)
        reused += 1
    else:
        vectors = encode(model, batch)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.save(file, vectors)
        os.replace(temporary, path)  # a half-written checkpoint never gets the final name
    check(vectors, len(batch))
    chunks.append(vectors)
    print(f"{start + len(batch)} / {len(texts)} documents, {time.time() - encode_started:.0f} s")
encode_seconds = time.time() - encode_started
embeddings = np.concatenate(chunks)
check(embeddings, len(ids))

# %%
meta = {
    "config": CONFIG,
    "git_hash": GIT_HASH,
    "seed": SEED,
    "gpu": GPU,
    "timing": {
        "encode_seconds": encode_seconds,
        "total_seconds": time.time() - STARTED,
        "reused_chunks": reused,
        "note": "Kaggle timing, not a latency result",
    },
    "batch_size": BATCH_SIZE,
    "check_lowest_cosine": lowest,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "packages": PACKAGES,
    },
}
np.save(WORK / "embeddings.npy", embeddings)
with zipfile.ZipFile(OUTPUT, "w") as archive:
    archive.write(WORK / "embeddings.npy", "embeddings.npy")
    archive.writestr("ids.json", json.dumps(ids))
    archive.writestr("meta.json", json.dumps(meta, indent=2))
    archive.write(DATA_ZIP, "fiqa.zip")
    for path in sorted(MODEL_DIR.rglob("*")):
        name = path.relative_to(MODEL_DIR)
        if path.is_file() and name.parts[0] != ".cache":
            archive.write(path, f"model/{name.as_posix()}")
with zipfile.ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None, "zip is damaged"
    print("\n".join(archive.namelist()))

# Only the zip is left in the output, so there is one thing to download.
(WORK / "embeddings.npy").unlink()
DATA_ZIP.unlink()
shutil.rmtree(MODEL_DIR)
shutil.rmtree(CHECKPOINTS)
print(f"ALL DONE: download {OUTPUT.name} ({OUTPUT.stat().st_size / 1e6:.0f} MB)")
