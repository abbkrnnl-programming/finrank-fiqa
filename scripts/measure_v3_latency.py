"""Full-system latency of the v3 finalist on this Mac's CPU. Writes reports/v3_latency.json.

From the question's text to the final ranking: encode, exact search, rerank 20 or 50 documents,
blend with DenseOn. Blending is always included, because it costs almost nothing; its weight does
not change the time. Same 50 DEV questions as in scripts/measure_latency.py. No labels are loaded.
Refuses to run on battery. Close other apps first.
"""

import json
import os
import sys

import numpy as np
from measure_embedder_latency import embedder_system
from measure_latency import QUERIES, SEED, WARMUP, on_mains_power, summarize_times
from safetensors.torch import load_file

from finrank import student_runs as runs
from finrank.blend import blend
from finrank.data import load_corpus, load_queries
from finrank.evaluate import rank_documents
from finrank.runs import ROOT, git_state
from finrank.student_import import ARTIFACT_DIR
from finrank.students import load_student, predict
from finrank.systems import System, machine, query_times

WEIGHT = 0.5


def main() -> None:
    if not on_mains_power():
        sys.exit("Plug the Mac in first.")
    load_before = os.getloadavg()
    summary = json.loads((ROOT / "reports" / "v3_runs" / "summary.json").read_text())
    student, recipe = summary["choices"]["finalist"], summary["choices"]["recipe"]
    names = [runs.run_name(student, recipe, seed) for seed in runs.SEEDS]
    kept = max(names, key=summary["held_out_ndcg@10"].__getitem__)
    corpus, queries = load_corpus(), load_queries("dev")
    ids = np.random.default_rng(SEED).choice(sorted(queries), size=QUERIES, replace=False)
    sample = {str(q): queries[q] for q in ids}

    first = embedder_system("denseon")
    model = load_student(student)
    model.load_state_dict(load_file(ARTIFACT_DIR / kept / "weights.safetensors"))
    model.eval()

    def reranked(depth: int) -> System:
        def search(text: str) -> dict[str, float]:
            found = first.search(text)
            head = rank_documents(found)[:depth]
            scores = predict(model, [(text, corpus[d]) for d in head])
            return blend(found, dict(zip(head, scores.tolist(), strict=True)), depth, WEIGHT)

        return System({"depth": depth}, first.index_bytes, search)

    systems = {"DenseOn": first, f"{student}@20": reranked(20), f"{student}@50": reranked(50)}
    results = {}
    for name, system in systems.items():
        results[name] = summarize_times(query_times(system, sample, WARMUP)[1])
        print(name, results[name], flush=True)
    report = {
        "run": kept,
        "latency": results,
        "measured": "from the question's text to the blended ranking, one question at a time",
        "seed": SEED,
        "on_mains_power": on_mains_power(),
        "load_average_before": load_before,
        "load_average_after": os.getloadavg(),
        "machine": machine(),
    } | git_state()
    (ROOT / "reports" / "v3_latency.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
