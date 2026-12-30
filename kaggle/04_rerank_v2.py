# %% [markdown]
# # 04: Score DenseOn's top 50 with three stronger rerankers
#
# Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Then choose
# **Save Version > Save & Run All (Commit)**, or **Run All**.
#
# Output: `finrank_04_rerank_v2.zip`. The notebook checks every model first and stops there if a
# check fails. There are no relevance labels here: only query ids, document ids, texts and scores.
# Do not edit this notebook: it is generated from `kaggle/04_rerank_v2.py`.

# %%
import subprocess
import sys

GIT_HASH = "__GIT_HASH__"
SEED = 0
CONFIG = {
    "rerankers": {
        "qwen3-reranker-4b": {
            "model": "Qwen/Qwen3-Reranker-4B",
            "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
            "prompt": "<|im_start|>system\nJudge whether the Document meets the requirements based "
            "on the Query and the Instruct provided. Note that the answer can only be "
            '"yes" or "no".<|im_end|>\n<|im_start|>user\n'
            "<Instruct>: Given a web search query, retrieve relevant passages that answer the "
            "query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "example": [
                ["What is the capital of China?", "The capital of China is Beijing."],
                [
                    "What is the capital of China?",
                    "Gravity is a force that attracts two bodies towards each other. It gives "
                    "weight to physical objects and is responsible for the movement of planets "
                    "around the sun.",
                ],
            ],
            "example_scores": [6.4375, -14.375],
            "batch_size": 16,
        },
        "mxbai-rerank-large-v2": {
            "model": "mixedbread-ai/mxbai-rerank-large-v2",
            "revision": "ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6",
            "prompt": "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a "
            "helpful assistant.<|im_end|>\n<|im_start|>user\nquery: {query}\n"
            "document: {document}\nYou are a search relevance expert who evaluates how well "
            "documents match search queries. For each query-document pair, carefully analyze the "
            "semantic relationship between them, then provide your binary relevance judgment "
            "(0 for not relevant, 1 for relevant).\nRelevance:<|im_end|>\n"
            "<|im_start|>assistant\n",
            "example": [
                [
                    "Who wrote 'To Kill a Mockingbird'?",
                    "'To Kill a Mockingbird' is a novel by Harper Lee published in 1960. It was "
                    "immediately successful, winning the Pulitzer Prize, and has become a classic "
                    "of modern American literature.",
                ],
                [
                    "Who wrote 'To Kill a Mockingbird'?",
                    "The novel 'Moby-Dick' was written by Herman Melville and first published in "
                    "1851. It is considered a masterpiece of American literature and deals with "
                    "complex themes of obsession, revenge, and the conflict between good and evil.",
                ],
            ],
            "example_scores": [12.0, 0.5],
            "batch_size": 32,
        },
        "bge-reranker-v2-m3": {
            "model": "BAAI/bge-reranker-v2-m3",
            "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            "prompt": "<s> {query}</s></s> {document}</s>",
            "example": [
                [
                    "what is panda?",
                    "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or "
                    "simply panda, is a bear species endemic to China.",
                ],
                ["what is panda?", "hi"],
            ],
            "example_scores": [5.26171875, -8.1875],
            "batch_size": 64,
        },
    },
    "document_tokens": 1024,
    "dtype": "float16",
    "check_dtype": "float32",
    "score": "raw logit, or logit of yes minus logit of no",
}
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
import gc
import hashlib
import json
import os
import platform
import shutil
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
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
OUTPUT = WORK / "finrank_04_rerank_v2.zip"
DEVICES = ["cuda:0", "cuda:1"]
CHUNK_SIZE = 1000
CHECK_SIZE = 100
SMALL_DEPTH = 20
MAX_HOURS_PER_MODEL = 5
MAX_HOURS_IN_TOTAL = 11  # Kaggle stops a session after 12 hours
MAX_DIFFERENCE = 0.5  # largest allowed change of a score between float16 and float32
MIN_CORRELATION = 0.999
MAX_CARD_DIFFERENCE = 1.0  # the cards used a coarser format, bfloat16

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.device_count() != 2:
    raise SystemExit("Two GPUs are needed. Set Accelerator to 'GPU T4 x2' and run again.")
GPU = " + ".join(torch.cuda.get_device_name(i) for i in range(2))
print("GPU:", GPU, "| torch", torch.__version__, "| commit", GIT_HASH)

# %% [markdown]
# ## The pairs to score
# The fast system's top 50 documents for every DEV query, packed as text.

# %%
PACKED_INPUTS = "__INPUTS__"
inputs = json.loads(zlib.decompress(base64.b64decode(PACKED_INPUTS)))
query_ids, doc_ids = inputs["query_ids"], inputs["doc_ids"]
DEPTH = len(doc_ids[0])
assert all(len(set(row)) == DEPTH for row in doc_ids), "bad candidate lists"
print(f"First stage {inputs['first_stage']}: {len(query_ids)} queries x {DEPTH} documents")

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
print("Pairs:", len(pairs))

# %% [markdown]
# ## Loading and scoring
# Every model gets one copy per GPU. The two copies share the work.


# %%
def load(name: str, dtype: str, device: str | None) -> CrossEncoder:
    """On one GPU, or split over both if device is None (float32 needs twice the memory)."""
    placement = {} if device else {"device_map": "auto"}
    return CrossEncoder(
        CONFIG["rerankers"][name]["model"],
        revision=CONFIG["rerankers"][name]["revision"],
        model_kwargs={"dtype": dtype, "attn_implementation": "sdpa"} | placement,
        activation_fn=torch.nn.Identity(),  # raw scores: a sigmoid would squash them together
        device=device,
    )


def shorten(model: CrossEncoder, texts: list[str]) -> list[str]:
    """Cut the documents, not the finished prompt: some prompts end with the instruction."""
    encoded = model.tokenizer(
        texts,
        add_special_tokens=False,
        truncation=True,
        max_length=CONFIG["document_tokens"],
        return_offsets_mapping=True,
    )
    ends = [offsets[-1][1] if offsets else 0 for offsets in encoded["offset_mapping"]]
    return [text[:end] for text, end in zip(texts, ends, strict=True)]


def score(model: CrossEncoder, name: str, batch: list[tuple[str, str]]) -> np.ndarray:
    documents = shorten(model, [document for _, document in batch])
    ready = [(query, document) for (query, _), document in zip(batch, documents, strict=True)]
    size = CONFIG["rerankers"][name]["batch_size"]
    scores = model.predict(ready, batch_size=size, show_progress_bar=False).astype(np.float32)
    assert scores.shape == (len(batch),), scores.shape
    return scores


def score_on_both(models: list, name: str, batch: list[tuple[str, str]]) -> np.ndarray:
    """Every second pair goes to the second GPU, so both get equally long texts."""
    scores = np.empty(len(batch), dtype=np.float32)
    with ThreadPoolExecutor(len(models)) as pool:
        jobs = [pool.submit(score, m, name, batch[i :: len(models)]) for i, m in enumerate(models)]
        for i, job in enumerate(jobs):
            scores[i :: len(models)] = job.result()
    return scores


def free_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


# %% [markdown]
# ## 100-pair check, for all models before any long work
# For each model:
# 1. the prompt is the one from the model card, and the card's example gets the card's scores;
# 2. a good answer beats a bad one;
# 3. 100 random pairs give no NaN, and float16 agrees with float32;
# 4. the longest texts fit in memory;
# 5. the estimated time decides between the top 50 and the top 20.

# %%
QUESTION = "How are stock dividends taxed?"
GOOD = "Dividends are taxed as income. Qualified dividends get the lower capital gains tax rate."
BAD = "Preheat the oven and bake the bread for forty minutes."
check_rows = np.random.default_rng(SEED).choice(len(pairs), size=CHECK_SIZE, replace=False)
sample = [pairs[i] for i in check_rows]
by_length = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))


def check_prompt(model: CrossEncoder, name: str) -> None:
    settings = CONFIG["rerankers"][name]
    question, document = settings["example"][0]
    prompt = model.prompts.get(model.default_prompt_name) if model.default_prompt_name else None
    features = model.preprocess([(question, document)], prompt=prompt)
    text = model.tokenizer.decode(features["input_ids"][0])
    expected = settings["prompt"].format(query=question, document=document)
    assert text == expected, f"{name} reads another prompt: {text!r}"
    scores = score(model, name, [tuple(pair) for pair in settings["example"]])
    difference = np.abs(scores - settings["example_scores"]).max()
    assert difference < MAX_CARD_DIFFERENCE, f"{name}: {scores}, not the model card's scores"


def compare(half: np.ndarray, full: np.ndarray) -> dict[str, float]:
    """How far float16 scores are from float32 scores of the same pairs."""
    return {
        "largest_difference": float(np.abs(half - full).max()),
        "correlation": float(np.corrcoef(half, full)[0, 1]),
    }


checks, check_scores, depths = {}, {}, {}
for name in CONFIG["rerankers"]:
    models = [load(name, CONFIG["dtype"], device) for device in DEVICES]
    for model in models:
        check_prompt(model, name)
        good, bad = score(model, name, [(QUESTION, GOOD), (QUESTION, BAD)])
        assert good > bad + 1, f"{name}: good answer {good}, bad answer {bad}"
    started = time.time()
    twice = score_on_both(models, name, [pair for pair in sample for _ in models])
    seconds = time.time() - started  # both GPUs scored all 100 pairs
    half, second_gpu = twice[0::2], twice[1::2]
    assert np.isfinite(twice).all(), f"{name}: NaN or infinity in {CONFIG['dtype']}"
    longest = [pairs[i] for i in by_length[: 2 * CONFIG["rerankers"][name]["batch_size"]]]
    assert np.isfinite(score_on_both(models, name, longest)).all(), f"{name}: NaN in long texts"
    del models, model
    free_memory()

    model = load(name, CONFIG["check_dtype"], None)
    full = score(model, name, sample)
    assert np.isfinite(full).all(), f"{name}: NaN or infinity in {CONFIG['check_dtype']}"
    del model
    free_memory()

    hours = seconds / (2 * CHECK_SIZE) * len(pairs) / 3600
    depths[name] = DEPTH if hours <= MAX_HOURS_PER_MODEL else SMALL_DEPTH
    check_scores[name] = np.stack([half, full])
    precision = compare(half, full)
    assert precision["largest_difference"] < MAX_DIFFERENCE, f"{name}: {precision}"
    assert precision["correlation"] > MIN_CORRELATION, f"{name}: {precision}"
    checks[name] = precision | {
        "largest_difference_between_gpus": float(np.abs(half - second_gpu).max()),
        "estimated_hours_for_top_50": hours,
    }
    print(f"{name}: check passed, good {good:.2f}, bad {bad:.2f}, {checks[name]}")
    print(f"{name}: about {hours * depths[name] / DEPTH:.1f} hours for the top {depths[name]}")

total = sum(checks[n]["estimated_hours_for_top_50"] * depths[n] / DEPTH for n in depths)
print(f"ESTIMATED TOTAL: {total:.1f} hours after the checks")
assert total + (time.time() - STARTED) / 3600 < MAX_HOURS_IN_TOTAL, "too long for one session"

# %% [markdown]
# ## Score everything
# Longest texts first, so the time left is overestimated at the start. Each chunk is saved. In an
# interactive session that stopped, choose Run All again and finished chunks are reused.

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

all_scores, score_seconds, rescored, reused = {}, {}, {}, 0
for name, depth in depths.items():
    models = [load(name, CONFIG["dtype"], device) for device in DEVICES]
    order = [i for i in by_length if i % DEPTH < depth]  # i % DEPTH is the first-stage rank
    scores = np.full(len(pairs), np.nan, dtype=np.float32)
    model_started = time.time()
    for start in range(0, len(order), CHUNK_SIZE):
        rows = order[start : start + CHUNK_SIZE]
        path = CHECKPOINTS / f"{name}_top{depth}_{start:06d}.npy"
        if path.exists():
            scores[rows] = np.load(path)
            reused += 1
        else:
            scores[rows] = score_on_both(models, name, [pairs[i] for i in rows])
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.save(file, scores[rows])
            os.replace(temporary, path)  # a half-written checkpoint never gets the final name
        done, seconds = start + len(rows), time.time() - model_started
        left = seconds / done * (len(order) - done)
        print(f"{name}: {done} / {len(order)} pairs, {seconds:.0f} s, at most {left:.0f} s left")
    del models
    free_memory()

    # float16 can overflow on a rare text. Those pairs are scored again in float32.
    failed = [i for i in order if not np.isfinite(scores[i])]
    rescored[name] = len(failed)
    if failed:
        print(f"{name}: {len(failed)} pairs overflowed, scoring them in {CONFIG['check_dtype']}")
        model = load(name, CONFIG["check_dtype"], None)
        scores[failed] = score(model, name, [pairs[i] for i in failed])
        del model
        free_memory()
    score_seconds[name] = time.time() - model_started
    all_scores[name] = scores.reshape(len(query_ids), DEPTH)[:, :depth]
    assert np.isfinite(all_scores[name]).all(), f"{name}: NaN or infinity in float32 too"

    # The same 100 pairs again: other texts in the batch must not change a score much. This is
    # only recorded, so that nothing is lost after hours of work. The import checks the limits.
    kept = check_rows % DEPTH < depth
    final = compare(scores[check_rows[kept]], check_scores[name][1][kept])
    checks[name]["final_scores_against_float32"] = final
    print(f"{name}: final scores against float32: {final}")

# %%
meta = {
    "config": CONFIG,
    "git_hash": GIT_HASH,
    "seed": SEED,
    "gpu": GPU,
    "depth": depths,
    "timing": {
        "score_seconds": score_seconds,
        "total_seconds": time.time() - STARTED,
        "reused_chunks": reused,
        "note": "Kaggle timing with two GPUs, not a latency result",
    },
    "checks": checks,
    "pairs_rescored_in_float32": rescored,
    "versions": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "packages": PACKAGES,
    },
}
with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
    for prefix, arrays in (("scores", all_scores), ("check", check_scores)):
        for name, values in arrays.items():
            with archive.open(f"{prefix}_{name}.npy", "w") as file:
                np.save(file, values)
    archive.writestr("pairs_v2.json", json.dumps(inputs))
    archive.writestr("meta.json", json.dumps(meta, indent=2))
with zipfile.ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None, "zip is damaged"
    print("\n".join(archive.namelist()))

# Only the zip is left in the output, so there is one thing to download. If this cell is run
# again, the folder is already gone.
if CHECKPOINTS.exists():
    shutil.rmtree(CHECKPOINTS)
print(f"ALL DONE: download {OUTPUT.name} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")
