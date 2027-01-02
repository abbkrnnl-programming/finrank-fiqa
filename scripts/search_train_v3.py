"""Rank all TRAIN queries with DenseOn, for the v3 teacher scores. Loads no labels.

The query vectors are made on this Mac. For the 1,000 queries that Kaggle encoded in v2, both
vectors must agree.
"""

import sys

import numpy as np

from finrank import dense, embedders
from finrank.data import load_corpus, load_queries
from finrank.runs import ROOT, git_state, save_run
from finrank.systems import DEPTH

NAME = "denseon"
MIN_COSINE = 0.999


def main() -> None:
    if git_state()["code_modified"]:
        sys.exit("Commit the code first, so the run belongs to a known version.")
    queries = load_queries("train")
    doc_ids, vectors, from_kaggle = embedders.load_vectors(NAME)
    if doc_ids != list(load_corpus()):
        sys.exit("The imported vectors do not match the corpus.")
    model = embedders.load_model(NAME)
    query_vectors = embedders.encode(model, NAME, list(queries.values()), "query")
    both = [
        (v, from_kaggle[q]) for q, v in zip(queries, query_vectors, strict=True) if q in from_kaggle
    ]
    lowest = min(float(a @ b) for a, b in both)
    if len(both) != embedders.CONFIG["train_queries"] or lowest < MIN_COSINE:
        sys.exit(f"{len(both)} queries compared with Kaggle, lowest cosine {lowest}")
    run = dense.search(list(queries), query_vectors, doc_ids, vectors, DEPTH)
    config = embedders.CONFIG["embedders"][NAME] | {"depth": DEPTH, "split": "train"}
    save_run(f"{NAME}_train", run, config, seed=None, timing={})
    np.save(ROOT / "artifacts" / f"{NAME}_train_queries.npy", query_vectors)
    print(f"{len(run)} queries, top {DEPTH}, lowest cosine to Kaggle {lowest:.6f}")


if __name__ == "__main__":
    main()
