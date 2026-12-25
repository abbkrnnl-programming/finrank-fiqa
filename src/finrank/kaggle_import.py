"""Validate a Kaggle embeddings zip before it enters the project.

The zip holds three files at its top level:
  embeddings.npy  float32, shape (documents, dim), each row of length 1
  ids.json        document ids, in the same order as the rows
  meta.json       config, git_hash, seed, gpu, timing
"""

import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

FILES = ("embeddings.npy", "ids.json", "meta.json")
META_KEYS = ("config", "git_hash", "seed", "gpu", "timing")
CONFIG_KEYS = ("model", "model_revision", "max_seq_length", "doc_prefix", "dim")
SAMPLE_SIZE = 50
MIN_COSINE = 0.999

# Takes the notebook's config and a list of texts, returns one vector per text.
Encoder = Callable[[dict[str, Any], list[str]], np.ndarray]


class ImportCheckError(ValueError):
    """The zip failed a check and must not be imported."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ImportCheckError(message)


def check_meta(meta: dict[str, Any]) -> None:
    missing = [key for key in META_KEYS if key not in meta]
    require(not missing, f"meta.json is missing {missing}")
    missing = [key for key in CONFIG_KEYS if key not in meta["config"]]
    require(not missing, f"meta.json config is missing {missing}")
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
    vectors: np.ndarray,
    texts: list[str],
    config: dict[str, Any],
    encode: Encoder,
    seed: int = 0,
) -> float:
    """Re-encode a random sample locally and return the lowest cosine similarity."""
    size = min(SAMPLE_SIZE, len(texts))
    sample = np.random.default_rng(seed).choice(len(texts), size=size, replace=False)
    local = encode(config, [texts[i] for i in sample])
    expected = (size, vectors.shape[1])
    require(local.shape == expected, f"local model gives {local.shape}, expected {expected}")
    remote = vectors[sample]
    norms = np.linalg.norm(local, axis=1) * np.linalg.norm(remote, axis=1)
    lowest = float(((local * remote).sum(axis=1) / norms).min())
    require(lowest > MIN_COSINE, f"lowest cosine is {lowest:.6f}, must be > {MIN_COSINE}")
    return lowest


def import_embeddings(
    zip_path: Path, target: Path, corpus: dict[str, str], encode: Encoder
) -> float:
    """Run every check, then copy the three files to target. Returns the lowest cosine."""
    require(not target.exists(), f"{target} already exists")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            require(sorted(names) == sorted(FILES), f"expected {FILES}, found {names}")
            archive.extractall(tmp)
        meta = json.loads((Path(tmp) / "meta.json").read_text())
        ids = json.loads((Path(tmp) / "ids.json").read_text())
        vectors = np.load(Path(tmp) / "embeddings.npy", allow_pickle=False)

        check_meta(meta)
        check_vectors(vectors, ids, list(corpus), meta["config"]["dim"])
        lowest = check_reencoded(vectors, list(corpus.values()), meta["config"], encode)

        # Copy to a temporary name first, so an interrupted copy never looks complete.
        partial = target.with_name(target.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(tmp, partial)
        partial.rename(target)
    return lowest
