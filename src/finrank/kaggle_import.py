"""Validate a Kaggle zip before it enters the project.

An embeddings zip holds:
  embeddings.npy  float32, shape (documents, dim), each row of length 1
  ids.json        document ids, in the same order as the rows
  meta.json       config, git_hash, seed, gpu, timing
  fiqa.zip        the raw dataset (optional)
  model/          the model files (optional)

A reranker zip holds:
  scores_<reranker>.npy  float32, shape (queries, depth), one file per reranker
  pairs.json             the scored query and document ids, as sent to Kaggle
  meta.json              as above

An embedders zip holds, for each of several models:
  <model>_documents.npy  float32, shape (documents, dim), each row of length 1
  <model>_queries.npy    the same for the DEV queries and then the TRAIN queries
and once:
  doc_ids.json           document ids, in the order of the rows
  inputs.json            the query ids and checksums, as sent to Kaggle
  meta.json              as above

A v2 reranker zip holds:
  scores_<reranker>.npy  float32, shape (queries, depth), scored in float16
  check_<reranker>.npy   float32, shape (2, 100): the same 100 pairs in float16 and in float32
  pairs_v2.json          the query and document ids, as sent to Kaggle (pairs_v2_test.json for TEST)
  meta.json              as above, plus the depth of each reranker
"""

import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

FILES = ("embeddings.npy", "ids.json", "meta.json")
META_KEYS = ("config", "git_hash", "seed", "gpu", "timing")
MODEL_FILE_TYPES = (".json", ".txt", ".safetensors")  # no formats that can run code
SAMPLE_SIZE = 50
MIN_COSINE = 0.999
MAX_SCORE_DIFFERENCE = 0.01  # raw reranker scores spread over many units
MAX_PRECISION_DIFFERENCE = 0.5  # float16 against float32; the notebook uses the same limits
MIN_CORRELATION = 0.999

# Both get the folder with the unpacked zip, so they can use the packed dataset and model.
CorpusLoader = Callable[[Path], dict[str, str]]
Encoder = Callable[[Path, list[str]], np.ndarray]
# Reranker name and (query, document) texts -> scores.
PairScorer = Callable[[str, list[tuple[str, str]]], np.ndarray]
# Model name, texts and "query" or "document" -> vectors.
TextEncoder = Callable[[str, list[str], str], np.ndarray]


class ImportCheckError(ValueError):
    """The zip failed a check and must not be imported."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ImportCheckError(message)


def check_names(names: list[str]) -> None:
    """Reject unknown files, and paths that would unpack outside the target folder."""
    missing = [name for name in FILES if name not in names]
    require(not missing, f"zip is missing {missing}")
    for name in names:
        path = PurePosixPath(name)
        is_model = (
            path.parts[0] == "model" and ".." not in path.parts and path.suffix in MODEL_FILE_TYPES
        )
        require(name in (*FILES, "fiqa.zip") or is_model, f"unexpected file in zip: {name}")


def check_meta(meta: dict[str, Any], expected_config: dict[str, Any]) -> None:
    missing = [key for key in META_KEYS if key not in meta]
    require(not missing, f"meta.json is missing {missing}")
    require(
        meta["config"] == expected_config,
        f"config is {meta['config']}, this project expects {expected_config}",
    )
    require(
        re.fullmatch(r"[0-9a-f]{40}", str(meta["git_hash"])) is not None,
        "git_hash is not a full commit hash",
    )


def check_vectors(vectors: np.ndarray, ids: list[str], corpus_ids: list[str], dim: int) -> None:
    require(vectors.ndim == 2, f"expected a 2-D array, got shape {vectors.shape}")
    require(vectors.dtype == np.float32, f"expected float32, got {vectors.dtype}")
    require(
        len(vectors) == len(ids) == len(corpus_ids),
        f"row counts differ: {len(vectors)} vectors, {len(ids)} ids, {len(corpus_ids)} documents",
    )
    require(ids == corpus_ids, "ids differ from the corpus, or are in a different order")
    require(vectors.shape[1] == dim, f"vector size is {vectors.shape[1]}, config says {dim}")
    require(bool(np.isfinite(vectors).all()), "vectors contain NaN or infinity")
    norms = np.linalg.norm(vectors, axis=1)
    require(bool(np.allclose(norms, 1.0, atol=1e-3)), "vectors are not normalized")


def check_reencoded(
    vectors: np.ndarray, texts: list[str], folder: Path, encode: Encoder, seed: int = 0
) -> float:
    """Re-encode a random sample locally and return the lowest cosine similarity."""
    size = min(SAMPLE_SIZE, len(texts))
    sample = np.random.default_rng(seed).choice(len(texts), size=size, replace=False)
    local = encode(folder, [texts[i] for i in sample])
    expected = (size, vectors.shape[1])
    require(local.shape == expected, f"local model gives {local.shape}, expected {expected}")
    remote = vectors[sample]
    norms = np.linalg.norm(local, axis=1) * np.linalg.norm(remote, axis=1)
    lowest = float(((local * remote).sum(axis=1) / norms).min())
    require(lowest > MIN_COSINE, f"lowest cosine is {lowest:.6f}, must be > {MIN_COSINE}")
    return lowest


def check_scores(name: str, scores: np.ndarray, shape: tuple[int, int]) -> None:
    require(scores.dtype == np.float32, f"{name}: expected float32, got {scores.dtype}")
    require(scores.shape == shape, f"{name}: row counts differ: {scores.shape}, expected {shape}")
    require(bool(np.isfinite(scores).all()), f"{name}: scores contain NaN or infinity")


def check_rescored(
    name: str, scores: np.ndarray, pairs: list[tuple[str, str]], score: PairScorer, seed: int = 0
) -> float:
    """Score a random sample of pairs locally and return the largest difference."""
    size = min(SAMPLE_SIZE, len(pairs))
    sample = np.random.default_rng(seed).choice(len(pairs), size=size, replace=False)
    local = score(name, [pairs[i] for i in sample])
    require(local.shape == (size,), f"{name}: local model gives shape {local.shape}")
    largest = float(np.abs(local - scores.reshape(-1)[sample]).max())
    require(
        largest < MAX_SCORE_DIFFERENCE,
        f"{name}: largest difference is {largest:.6f}, must be < {MAX_SCORE_DIFFERENCE}",
    )
    return largest


@contextmanager
def unpacked(zip_path: Path, check: Callable[[list[str]], None]) -> Iterator[Path]:
    """Unpack into a temporary folder, after checking the file names."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as archive:
            check(archive.namelist())
            archive.extractall(tmp)
        yield Path(tmp)


def copy_to(folder: Path, target: Path) -> None:
    """Copy to a temporary name first, so an interrupted copy never looks complete."""
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(folder, partial)
    partial.rename(target)


def import_embeddings(
    zip_path: Path,
    target: Path,
    expected_config: dict[str, Any],
    load_corpus: CorpusLoader,
    encode: Encoder,
) -> float:
    """Run every check, then copy the files to target. Returns the lowest cosine."""
    require(not target.exists(), f"{target} already exists")
    with unpacked(zip_path, check_names) as folder:
        meta = json.loads((folder / "meta.json").read_text())
        ids = json.loads((folder / "ids.json").read_text())
        vectors = np.load(folder / "embeddings.npy", allow_pickle=False)

        check_meta(meta, expected_config)
        corpus = load_corpus(folder)
        check_vectors(vectors, ids, list(corpus), expected_config["dim"])
        lowest = check_reencoded(vectors, list(corpus.values()), folder, encode)
        copy_to(folder, target)
    return lowest


def import_scores(
    zip_path: Path,
    target: Path,
    expected_config: dict[str, Any],
    expected_inputs: dict[str, Any],
    queries: dict[str, str],
    corpus: dict[str, str],
    score: PairScorer,
) -> dict[str, float]:
    """Run every check, then copy the files. Returns the largest difference per reranker."""
    require(not target.exists(), f"{target} already exists")
    files = {name: f"scores_{name}.npy" for name in expected_config["rerankers"]}
    allowed = sorted([*files.values(), "pairs.json", "meta.json"])

    def check(names: list[str]) -> None:
        require(sorted(names) == allowed, f"zip holds {sorted(names)}, expected {allowed}")

    query_ids, doc_ids = expected_inputs["query_ids"], expected_inputs["doc_ids"]
    with unpacked(zip_path, check) as folder:
        check_meta(json.loads((folder / "meta.json").read_text()), expected_config)
        inputs = json.loads((folder / "pairs.json").read_text())
        require(inputs == expected_inputs, "pairs.json differs from this project's candidates")
        scores = {n: np.load(folder / file, allow_pickle=False) for n, file in files.items()}
        for name, values in scores.items():
            check_scores(name, values, (len(query_ids), len(doc_ids[0])))
        pairs = [
            (queries[query_id], corpus[doc_id])
            for query_id, row in zip(query_ids, doc_ids, strict=True)
            for doc_id in row
        ]
        # Last, because it is the slow check.
        largest = {name: check_rescored(name, v, pairs, score) for name, v in scores.items()}
        copy_to(folder, target)
    return largest


def import_embedders(
    zip_path: Path,
    target: Path,
    expected_config: dict[str, Any],
    expected_inputs: dict[str, Any],
    query_texts: list[str],
    corpus: dict[str, str],
    encode: TextEncoder,
) -> dict[str, float]:
    """Run every check, then copy the files. Returns the lowest cosine per model.

    query_texts must be in the order of expected_inputs: DEV, then TRAIN.
    """
    require(not target.exists(), f"{target} already exists")
    models = expected_config["embedders"]
    arrays = [f"{name}_{part}.npy" for name in models for part in ("documents", "queries")]
    allowed = sorted([*arrays, "doc_ids.json", "inputs.json", "meta.json"])

    def check(names: list[str]) -> None:
        require(sorted(names) == allowed, f"zip holds {sorted(names)}, expected {allowed}")

    query_ids = expected_inputs["query_ids"]["dev"] + expected_inputs["query_ids"]["train"]
    lowest: dict[str, float] = {}
    with unpacked(zip_path, check) as folder:
        check_meta(json.loads((folder / "meta.json").read_text()), expected_config)
        inputs = json.loads((folder / "inputs.json").read_text())
        require(inputs == expected_inputs, "inputs.json differs from this project's queries")
        doc_ids = json.loads((folder / "doc_ids.json").read_text())
        parts = {
            "document": ("documents", doc_ids, list(corpus), list(corpus.values())),
            "query": ("queries", query_ids, query_ids, query_texts),
        }
        for name, settings in models.items():
            for part, ids, expected_ids, _ in parts.values():
                vectors = np.load(folder / f"{name}_{part}.npy", allow_pickle=False)
                check_vectors(vectors, ids, expected_ids, settings["dim"])
        # Last, because it is the slow check: 50 documents and 50 queries per model.
        for name in models:
            cosines = []
            for kind, (part, _, _, texts) in parts.items():
                vectors = np.load(folder / f"{name}_{part}.npy", allow_pickle=False)

                def local(_: Path, sample: list[str], name: str = name, kind: str = kind):  # noqa: ANN202
                    return encode(name, sample, kind)

                cosines.append(check_reencoded(vectors, texts, folder, local))
            lowest[name] = min(cosines)
        copy_to(folder, target)
    return lowest


def check_precision(name: str, half: np.ndarray, full: np.ndarray) -> float:
    """float16 scores against float32 scores of the same pairs. Returns the largest difference."""
    largest = float(np.abs(half - full).max())
    correlation = float(np.corrcoef(half, full)[0, 1])
    require(
        largest < MAX_PRECISION_DIFFERENCE and correlation > MIN_CORRELATION,
        f"{name}: largest difference {largest:.4f}, correlation {correlation:.5f}",
    )
    return largest


def import_rerankers_v2(
    zip_path: Path,
    target: Path,
    expected_config: dict[str, Any],
    expected_inputs: dict[str, Any],
    pairs: list[tuple[str, str]],
    check_rows: np.ndarray,
    local_checks: dict[str, tuple[str, int]],
    depths: tuple[int, int],
    score: Callable[[str, str, list[tuple[str, str]]], np.ndarray],
    pairs_file: str = "pairs_v2.json",
    one_row: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run every check, then copy the files. Returns what was compared for each reranker.

    pairs are the texts of expected_inputs, query by query. check_rows are the pairs scored in both
    precisions. local_checks says in which precision, and for how many pairs, a model is scored
    again on this Mac. A model that is missing there was only checked on Kaggle. With one_row, the
    lists may have different lengths, and the scores are one long row in the order of the pairs.
    """
    require(not target.exists(), f"{target} already exists")
    names = list(expected_config["rerankers"])
    arrays = [f"{prefix}_{name}.npy" for prefix in ("scores", "check") for name in names]
    allowed = sorted([*arrays, pairs_file, "meta.json"])

    def check(found: list[str]) -> None:
        require(sorted(found) == allowed, f"zip holds {sorted(found)}, expected {allowed}")

    queries, full_depth = len(expected_inputs["query_ids"]), len(expected_inputs["doc_ids"][0])
    if one_row:
        queries, full_depth = 1, len(pairs)
    results: dict[str, dict[str, Any]] = {}
    references = {}
    with unpacked(zip_path, check) as folder:
        meta = json.loads((folder / "meta.json").read_text())
        check_meta(meta, expected_config)
        inputs = json.loads((folder / pairs_file).read_text())
        require(inputs == expected_inputs, f"{pairs_file} differs from this project's candidates")
        for name in names:
            depth = meta.get("depth", {}).get(name)
            require(depth in depths, f"{name}: depth is {depth}, expected one of {depths}")
            scores = np.load(folder / f"scores_{name}.npy", allow_pickle=False)
            both = np.load(folder / f"check_{name}.npy", allow_pickle=False)
            check_scores(name, scores, (queries, depth))
            check_scores(name, both, (2, len(check_rows)))
            half, full = both
            rows, ranks = np.divmod(check_rows, full_depth)
            kept = ranks < depth
            final = scores[rows[kept], ranks[kept]]
            results[name] = {
                "depth": depth,
                "kaggle_float16_against_float32": check_precision(name, half, full),
                "final_scores_against_float32": check_precision(name, final, full[kept]),
            }
            references[name] = full
        # Last, because it is the slow check.
        for name, (dtype, size) in local_checks.items():
            local = score(name, dtype, [pairs[i] for i in check_rows[:size]])
            require(local.shape == (size,), f"{name}: local model gives shape {local.shape}")
            largest = check_precision(name, local, references[name][:size])
            if dtype == expected_config["check_dtype"]:  # same precision: the strict limit
                require(largest < MAX_SCORE_DIFFERENCE, f"{name}: largest difference {largest:.6f}")
            results[name]["this_mac"] = {
                "dtype": dtype,
                "pairs": size,
                "largest_difference": largest,
            }
        copy_to(folder, target)
    return results
