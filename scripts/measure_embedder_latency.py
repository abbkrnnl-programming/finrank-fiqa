"""Measure query latency of bge-small and the v2 embedders on this Mac's CPU.

Writes reports/v2_embedder_latency.json. Same method and same 50 DEV queries as
scripts/measure_latency.py: one query at a time, encode and exact search. Needs the imported
vectors. Refuses to run on battery. Close other apps first.
"""

import json
import os
import sys

import numpy as np
from measure_latency import QUERIES, SEED, WARMUP, on_mains_power, summarize_times

from finrank import dense, embedders
from finrank.data import load_corpus, load_queries
from finrank.runs import ROOT, git_state
from finrank.selection import BASELINE
from finrank.systems import BUILDERS, DEPTH, System, machine, query_times


def embedder_system(name: str) -> System:
    doc_ids, vectors, _ = embedders.load_vectors(name)
    model = embedders.load_model(name)

    def search(text: str) -> dict[str, float]:
        query_vector = embedders.encode(model, name, [text], "query")
        return dense.search(["q"], query_vector, doc_ids, vectors, DEPTH)["q"]

    return System(embedders.CONFIG["embedders"][name], vectors.nbytes, search)


def main() -> None:
    if not on_mains_power():
        sys.exit("Plug the Mac in first.")
    load_before = os.getloadavg()
    queries = load_queries("dev")
    ids = np.random.default_rng(SEED).choice(sorted(queries), size=QUERIES, replace=False)
    sample = {str(query_id): queries[query_id] for query_id in ids}

    results = {}
    for name in (BASELINE, *embedders.CONFIG["embedders"]):
        system = BUILDERS[BASELINE](load_corpus()) if name == BASELINE else embedder_system(name)
        results[name] = summarize_times(query_times(system, sample, WARMUP)[1])
        results[name]["index_mb"] = system.index_bytes / 1e6
        print(name, results[name], flush=True)
        del system

    report = {
        "latency": results,
        "seed": SEED,
        "on_mains_power": on_mains_power(),
        "load_average_before": load_before,
        "machine": machine(),
    } | git_state()
    path = ROOT / "reports" / "v2_embedder_latency.json"
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
