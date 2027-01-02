"""Time the v3 student candidates on this Mac's CPU. Writes reports/v3_student_latency.json.

Only the reranking step: one query at a time, with DenseOn's best 20, 50 and 100 documents. No
labels are used and no quality is measured. Refuses to run on battery unless --on-battery is given;
the report then says so, and its numbers are preliminary.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

from finrank.data import load_corpus, load_queries
from finrank.evaluate import rank_documents
from finrank.runs import ROOT, git_state, load_run
from finrank.students import BATCH_SIZE, MAX_LENGTH, MODELS, load_student, predict
from finrank.systems import machine

SEED = 0
QUERIES = {20: 20, 50: 10, 100: 10}  # depth -> how many queries are timed
WARMUP = 2


def on_mains_power() -> bool:
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def low_power_mode() -> bool:
    lines = subprocess.check_output(["pmset", "-g"], text=True).splitlines()
    return any(line.split() == ["lowpowermode", "1"] for line in lines)


def main() -> None:
    if not on_mains_power() and "--on-battery" not in sys.argv:
        sys.exit("Plug the Mac in first, or accept preliminary numbers with --on-battery.")
    load_before = os.getloadavg()
    corpus, queries = load_corpus(), load_queries("dev")
    run = load_run(ROOT / "runs" / "denseon_dev.trec")
    ids = np.random.default_rng(SEED).choice(sorted(queries), max(QUERIES.values()), replace=False)
    pairs = {q: [(queries[q], corpus[d]) for d in rank_documents(run[q])] for q in ids.tolist()}

    results: dict[str, dict[str, dict[str, float]]] = {}
    for name in MODELS:
        model = load_student(name)
        for q in list(pairs)[:WARMUP]:
            predict(model, pairs[q][:20])
        results[name] = {}
        for depth, count in QUERIES.items():
            times = []
            for q in list(pairs)[:count]:
                start = time.perf_counter()
                predict(model, pairs[q][:depth])
                times.append((time.perf_counter() - start) * 1000)
            results[name][str(depth)] = {
                "queries": count,
                "p50_ms": float(np.median(times)),
                "max_ms": max(times),
            }
        parameters = sum(p.numel() for p in model.parameters())
        results[name]["parameters"] = parameters
        print(name, parameters, results[name], flush=True)
        del model

    report = {
        "latency": results,
        "measured": "reranking only, one query at a time",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "on_mains_power": on_mains_power(),
        "low_power_mode": low_power_mode(),
        "load_average_before": load_before,
        "machine": machine(),
    } | git_state()
    (ROOT / "reports" / "v3_student_latency.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
