# %% [markdown]
# # 03: Encode documents and queries with three embedding models
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then choose **Run All**.
#
# Output: `finrank_03_embedders.zip`. Every step stops with an error if a check fails.
# There are no relevance labels here: only query ids, document ids, texts and vectors.
# Do not edit this notebook: it is generated from `kaggle/03_embedders.py`.

# %%
import subprocess
import sys

GIT_HASH = "__GIT_HASH__"
SEED = 0
CONFIG = {
    "embedders": {
        "denseon": {
            "model": "lightonai/DenseOn",
            "revision": "cb9947ebccb33862d24e3c7ca2edb25e51acd887",
            "query_prompt": "query: ",
            "document_prompt": "document: ",
            "dim": 768,
        },
        "gte-modernbert": {
            "model": "Alibaba-NLP/gte-modernbert-base",
            "revision": "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
            "query_prompt": "",
            "document_prompt": "",
            "dim": 768,
        },
        "qwen3-0.6b": {
            "model": "Qwen/Qwen3-Embedding-0.6B",
            "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            "query_prompt": "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:",
            "document_prompt": "",
            "dim": 1024,
        },
    },
    "max_seq_length": 512,
    "dtype": "float32",
    "train_queries": 1000,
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
from sentence_transformers import SentenceTransformer

STARTED = time.time()
WORK = Path("/kaggle/working")
CHECKPOINTS = WORK / "checkpoints"
OUTPUT = WORK / "finrank_03_embedders.zip"
DEVICE = "cuda"
BATCH_SIZE = 32
CHUNK_SIZE = 4096
CHECK_DOCUMENTS, CHECK_QUERIES = 80, 20
MIN_COSINE = 0.999

np.random.seed(SEED)
torch.manual_seed(SEED)
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Set Accelerator to 'GPU T4 x2' and choose Run All again.")
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__, "| commit", GIT_HASH)

# %% [markdown]
# ## The texts
# All documents, the dev queries and 1,000 fixed random train queries. This copy of FiQA holds
# only documents and queries, no labels. Checksums prove that the texts are the same as in the
# project.

# %%
PACKED_INPUTS = "__INPUTS__"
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


inputs = json.loads(zlib.decompress(base64.b64decode(PACKED_INPUTS)))
query_ids = inputs["query_ids"]["dev"] + inputs["query_ids"]["train"]
all_queries, all_documents = load_texts("queries"), load_texts("corpus")
documents = {d: text for d, text in all_documents.items() if text.strip()}
assert fingerprint({q: all_queries[q] for q in query_ids}) == inputs["queries_sha256"]
assert fingerprint(documents) == inputs["documents_sha256"]
doc_ids, doc_texts = list(documents), list(documents.values())
query_texts = [all_queries[q] for q in query_ids]
print("Documents:", len(doc_ids), "| queries:", len(query_ids))


# %%
def load(name: str, device: str) -> SentenceTransformer:
    settings = CONFIG["embedders"][name]
    loaded = SentenceTransformer(
        settings["model"],
        revision=settings["revision"],
        model_kwargs={"dtype": CONFIG["dtype"], "attn_implementation": "sdpa"},
        device=device,
    )
    loaded.max_seq_length = CONFIG["max_seq_length"]
    for kind in ("query", "document"):  # the prompts saved with the model must be ours
        own = loaded.prompts.get(kind) or ""
        assert own == settings[f"{kind}_prompt"], f"{name}: {kind} prompt is {own!r}"
    return loaded


def encode(encoder: SentenceTransformer, name: str, batch: list[str], kind: str) -> np.ndarray:
    prompt = CONFIG["embedders"][name][f"{kind}_prompt"]
    vectors = encoder.encode(
        [prompt + text for text in batch],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


def check(name: str, vectors: np.ndarray, rows: int) -> None:
    assert vectors.shape == (rows, CONFIG["embedders"][name]["dim"]), vectors.shape
    assert np.isfinite(vectors).all(), "NaN or infinity in vectors"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3), "not normalized"


def free_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# %% [markdown]
# ## 100-item check, for all three models before any long work
# The GPU must give the same vectors as the CPU, and an obviously good answer must beat a bad one.

# %%
QUESTION = "How are stock dividends taxed?"
GOOD = "Dividends are taxed as income. Qualified dividends get the lower capital gains tax rate."
BAD = "Preheat the oven and bake the bread for forty minutes."
check_cosine = {}
for name in CONFIG["embedders"]:
    model = load(name, DEVICE)
    question = encode(model, name, [QUESTION], "query")[0]
    good, bad = encode(model, name, [GOOD, BAD], "document") @ question
    assert good > bad + 0.1, f"{name}: good answer {good}, bad answer {bad}"
    samples = ((doc_texts[:CHECK_DOCUMENTS], "document"), (query_texts[:CHECK_QUERIES], "query"))
    on_gpu = np.concatenate([encode(model, name, texts, kind) for texts, kind in samples])
    del model
    free_memory()
    model = load(name, "cpu")
    on_cpu = np.concatenate([encode(model, name, texts, kind) for texts, kind in samples])
    del model
    free_memory()
    check(name, on_gpu, CHECK_DOCUMENTS + CHECK_QUERIES)
    check(name, on_cpu, CHECK_DOCUMENTS + CHECK_QUERIES)
    lowest = float((on_gpu * on_cpu).sum(axis=1).min())
    assert lowest > MIN_COSINE, f"{name}: GPU and CPU disagree, lowest cosine {lowest}"
    check_cosine[name] = lowest
    print(f"{name}: 100-item check passed, lowest cosine {lowest:.6f}")

# %% [markdown]
# ## Encode everything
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


def save(path: Path, vectors: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.save(file, vectors)
    os.replace(temporary, path)  # a half-written file never gets the final name


encode_seconds, reused, results = {}, 0, []
for name in CONFIG["embedders"]:
    model = load(name, DEVICE)
    model_started = time.time()
    for kind, texts in (("query", query_texts), ("document", doc_texts)):
        chunks = []
        for start in range(0, len(texts), CHUNK_SIZE):
            batch = texts[start : start + CHUNK_SIZE]
            path = CHECKPOINTS / f"{name}_{kind}_{start:06d}.npy"
            if path.exists():
                vectors = np.load(path)
                reused += 1
            else:
                vectors = encode(model, name, batch, kind)
                save(path, vectors)
            check(name, vectors, len(batch))
            chunks.append(vectors)
            done, seconds = start + len(batch), time.time() - model_started
            print(f"{name}: {done} / {len(texts)} {kind} texts, {seconds:.0f} s")
        file_name = f"{name}_{'queries' if kind == 'query' else 'documents'}.npy"
        merged = np.concatenate(chunks)
        check(name, merged, len(texts))
        save(WORK / file_name, merged)
        results.append(file_name)
    encode_seconds[name] = time.time() - model_started
    del model
    free_memory()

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
    "check_lowest_cosine": check_cosine,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "packages": PACKAGES,
    },
}
shutil.rmtree(CHECKPOINTS)  # everything is in the merged files now; this frees disk space
with zipfile.ZipFile(OUTPUT, "w") as archive:
    for file_name in results:
        archive.write(WORK / file_name, file_name)
        (WORK / file_name).unlink()
    archive.writestr("doc_ids.json", json.dumps(doc_ids))
    archive.writestr("inputs.json", json.dumps(inputs))
    archive.writestr("meta.json", json.dumps(meta, indent=2))
with zipfile.ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None, "zip is damaged"
    print("\n".join(archive.namelist()))
print(f"ALL DONE: download {OUTPUT.name} ({OUTPUT.stat().st_size / 1e6:.0f} MB)")
