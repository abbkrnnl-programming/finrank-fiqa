"""Measure full query latency on this Mac's CPU. Writes reports/latency.json.

One query at a time, from query text to final ranking (encode + search + rerank).
Refuses to run on battery, where macOS may slow the CPU down. Close other apps first.
bge-reranker-v2-m3 is slow, so it is timed on 10 queries. That is too few for a p95, so the
median and the maximum are reported instead.
"""

import json
import os
import subprocess
import sys

import numpy as np

from finrank.data import load_corpus, load_queries
from finrank.rerank import SYSTEMS
from finrank.runs import ROOT, git_state
from finrank.systems import BUILDERS, machine, query_times, reranked_system

SEED = 0
QUERIES, SLOW_QUERIES = 50, 10
WARMUP, SLOW_WARMUP = 5, 1


def on_mains_power() -> bool:
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def summarize_times(milliseconds: list[float]) -> dict[str, float]:
    summary = {"queries": len(milliseconds), "p50_ms": float(np.median(milliseconds))}
    if len(milliseconds) >= QUERIES:
        return summary | {"p95_ms": float(np.percentile(milliseconds, 95))}
    return summary | {"max_ms": max(milliseconds)}


def main() -> None:
    if not on_mains_power():
        sys.exit("Plug the Mac in first.")
    load_before = os.getloadavg()
    corpus, queries = load_corpus(), load_queries("dev")
    ids = np.random.default_rng(SEED).choice(sorted(queries), size=QUERIES, replace=False)
    sample = {str(query_id): queries[query_id] for query_id in ids}
    slow_sample = dict(list(sample.items())[:SLOW_QUERIES])

    results = {}
    dense = BUILDERS["bge-small"](corpus)
    for name in ("bm25_tuned", "bge-small", "rrf", "convex", *SYSTEMS):
        slow = name.startswith("bge-m3")
        if name in SYSTEMS:
            system = reranked_system(dense, corpus, name)
        else:
            system = dense if name == "bge-small" else BUILDERS[name](corpus)
        times = query_times(
            system, slow_sample if slow else sample, SLOW_WARMUP if slow else WARMUP
        )[1]
        results[name] = summarize_times(times)
        print(name, results[name], flush=True)
        del system

    report = {
        "latency": results,
        "seed": SEED,
        "on_mains_power": on_mains_power(),
        "load_average_before": load_before,
        "machine": machine(),
    } | git_state()
    (ROOT / "reports" / "latency.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
