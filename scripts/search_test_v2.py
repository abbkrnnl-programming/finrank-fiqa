"""Rank the TEST queries with DenseOn, for the reranking notebook. Loads no labels.

Runs only after the v2 system is frozen: reports/v2_final.json must be committed. The query vectors
are made on this Mac; the document vectors come from Kaggle.
"""

import subprocess
import sys

from finrank import dense, embedders
from finrank.data import load_corpus, load_queries
from finrank.rerank_v2 import final_system
from finrank.runs import ROOT, git_state, save_run
from finrank.systems import DEPTH


def main() -> None:
    path = ROOT / "reports" / "v2_final.json"
    if subprocess.check_output(["git", "status", "--porcelain", "--", path], cwd=ROOT):
        sys.exit("Commit reports/v2_final.json first: the choice must come before TEST.")
    if git_state()["code_modified"]:
        sys.exit("Commit the code first, so the run belongs to a known version.")
    name, queries = final_system()["fast_system"], load_queries("test")
    doc_ids, vectors, _ = embedders.load_vectors(name)
    if doc_ids != list(load_corpus()):
        sys.exit("The imported vectors do not match the corpus.")
    query_vectors = embedders.encode(
        embedders.load_model(name), name, list(queries.values()), "query"
    )
    run = dense.search(list(queries), query_vectors, doc_ids, vectors, DEPTH)
    config = embedders.CONFIG["embedders"][name] | {"depth": DEPTH, "split": "test"}
    save_run(f"{name}_test", run, config, seed=None, timing={})
    print(f"{len(run)} queries, top {DEPTH}")


if __name__ == "__main__":
    main()
