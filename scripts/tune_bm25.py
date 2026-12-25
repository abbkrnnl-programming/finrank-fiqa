"""Tune BM25 on DEV. Writes reports/bm25_tuning.json and runs/bm25_dev.{trec,json}."""

import json
import logging
import time

from finrank import bm25
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import bootstrap_ci, per_query_scores
from finrank.runs import ROOT, git_state, save_run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    corpus, queries, qrels = load_corpus(), load_queries("dev"), load_qrels("dev")

    start = time.perf_counter()
    grid = bm25.tune(corpus, queries, qrels)
    tuning_seconds = time.perf_counter() - start
    best = grid[0]
    config = {
        "k1": best["k1"],
        "b": best["b"],
        "variant": bm25.VARIANT,
        "stopwords": "en",
        "stemmer": "english",
        "depth": 100,
        "split": "dev",
    }

    start = time.perf_counter()
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), best["k1"], best["b"])
    index_seconds = time.perf_counter() - start
    start = time.perf_counter()
    run = bm25.search(index, list(corpus), queries)
    search_seconds = time.perf_counter() - start

    timing = {
        "tuning_seconds": tuning_seconds,
        "index_seconds": index_seconds,
        "search_seconds": search_seconds,
    }
    save_run("bm25_dev", run, config, seed=None, timing=timing)
    scores = per_query_scores(run, qrels)
    report = {
        "config": config,
        "ci95": {name: bootstrap_ci(values) for name, values in scores.items()},
        "best": best,
        "grid": grid,
    } | git_state()
    (ROOT / "reports" / "bm25_tuning.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"best": best, "worst": grid[-1], "ci95": report["ci95"]} | timing, indent=2))


if __name__ == "__main__":
    main()
