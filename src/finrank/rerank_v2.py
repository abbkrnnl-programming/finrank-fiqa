"""The v2 rerankers on DenseOn's top 50: settings, what Kaggle scores, and scoring on this Mac."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from finrank.evaluate import Run
from finrank.rerank import make_inputs
from finrank.runs import ROOT, load_run

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

ARTIFACT_DIR = ROOT / "artifacts" / "rerank_v2"
TEST_ARTIFACT_DIR = ROOT / "artifacts" / "rerank_v2_test"
DEPTH = 50
SMALL_DEPTH = 20  # for a model that would need more than 5 hours
CHECK_SIZE = 100
SEED = 0
# The Kaggle notebook must use exactly these settings; the import checks it.
# "prompt" is what the model reads. "example" and "example_scores" come from the model card, so
# a wrong prompt or a wrong revision shows up as different scores.
CONFIG: dict[str, Any] = {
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
# What fits on this Mac (8 GB): model -> precision, pairs, batch size. mxbai needs about 6 GB in
# float32, so it is checked in float16, which is slow on a CPU. Qwen3-Reranker-4B needs 8 GB in
# float16 and does not fit at all: the notebook checks it in float32 on both GPUs instead.
LOCAL_CHECKS: dict[str, tuple[str, int]] = {
    "bge-reranker-v2-m3": ("float32", 50),
    "mxbai-rerank-large-v2": ("float16", 10),
}
LOCAL_BATCH_SIZE = 1  # keeps memory low
Pair = tuple[str, str]


def notebook_inputs(queries: dict[str, str], corpus: dict[str, str]) -> dict[str, Any]:
    """The fast system's top 50 for every DEV query. No TEST queries, no labels."""
    name = json.loads((ROOT / "reports" / "v2_fusion.json").read_text())["fast_system"]
    run = load_run(ROOT / "runs" / f"{name}_dev.trec")
    return make_inputs(name, run, queries, corpus, DEPTH)


def final_system() -> dict[str, Any]:
    """The frozen v2 system, chosen on DEV."""
    return json.loads((ROOT / "reports" / "v2_final.json").read_text())


def frozen_config() -> dict[str, Any]:
    """The settings of kaggle/05_rerank_test.py: only the rerankers of the frozen system."""
    return CONFIG | {"rerankers": {n: CONFIG["rerankers"][n] for n in final_system()["rerankers"]}}


def frozen_inputs(queries: dict[str, str], corpus: dict[str, str]) -> dict[str, Any]:
    """The fast system's top 50 for every TEST query. No labels."""
    name = final_system()["fast_system"]
    run = load_run(ROOT / "runs" / f"{name}_test.trec")
    return make_inputs(name, run, queries, corpus, DEPTH)


def check_rows(pairs: int) -> np.ndarray:
    """The random pairs that the notebook scores twice, in both precisions."""
    return np.random.default_rng(SEED).choice(pairs, size=CHECK_SIZE, replace=False)


def load_model(name: str, dtype: str) -> "CrossEncoder":
    """A reranker on this Mac's CPU. Its own files hold the prompt and the scoring rule."""
    # Imported here so that the rest of this module can be used without loading PyTorch.
    import torch
    from sentence_transformers import CrossEncoder

    settings = CONFIG["rerankers"][name]
    return CrossEncoder(
        settings["model"],
        revision=settings["revision"],
        model_kwargs={"dtype": dtype, "attn_implementation": "sdpa"},
        activation_fn=torch.nn.Identity(),
        device="cpu",
    )


def shorten(model: "CrossEncoder", texts: list[str]) -> list[str]:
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


def score(
    model: "CrossEncoder", pairs: list[Pair], batch_size: int = LOCAL_BATCH_SIZE
) -> np.ndarray:
    """Raw scores. Higher = more relevant."""
    documents = shorten(model, [document for _, document in pairs])
    ready = [(query, document) for (query, _), document in zip(pairs, documents, strict=True)]
    return model.predict(ready, batch_size=batch_size, show_progress_bar=False).astype(np.float32)


def score_pairs(name: str, dtype: str, pairs: list[Pair]) -> np.ndarray:
    return score(load_model(name, dtype), pairs)


def pair_texts(
    inputs: dict[str, Any], queries: dict[str, str], corpus: dict[str, str]
) -> list[Pair]:
    """The texts to score, query by query and best document first, as in the notebook."""
    rows = zip(inputs["query_ids"], inputs["doc_ids"], strict=True)
    return [(queries[query_id], corpus[doc_id]) for query_id, row in rows for doc_id in row]


def load_scores(name: str, folder: Path = ARTIFACT_DIR, pairs_file: str = "pairs_v2.json") -> Run:
    """The imported Kaggle scores: query id -> document id -> raw score."""
    inputs = json.loads((folder / pairs_file).read_text())
    scores = np.load(folder / f"scores_{name}.npy")
    return {
        q: dict(zip(docs, row.tolist(), strict=True))
        for q, docs, row in zip(inputs["query_ids"], inputs["doc_ids"], scores, strict=True)
    }
