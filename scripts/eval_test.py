"""Evaluate finished systems on TEST, each one only once.

This is the only program that may load test labels. The systems below were fixed before
any test score was seen. A system that already has a test report is never evaluated again.
"""

import json
import sys

from finrank.data import load_corpus, load_qrels, load_queries
from finrank.runs import ROOT, git_state, save_run
from finrank.systems import BUILDERS, machine, summarize, timed_run

SYSTEMS = ("bm25_default", "bm25_tuned", "bge-small")
# Published test nDCG@10, only to check that this pipeline is correct. Never a tuning target.
PUBLISHED = {"bm25_default": 0.236, "bge-small": 0.403}
TOLERANCE = 0.015


def main() -> None:
    reports = {name: ROOT / "reports" / f"test_{name}.json" for name in SYSTEMS}
    todo = [name for name in SYSTEMS if not reports[name].exists()]
    if not todo:
        sys.exit("Every system has already been evaluated on TEST.")
    state = git_state()
    if state["code_modified"]:
        sys.exit("Commit the code first, so the results belong to a known version.")

    corpus, queries = load_corpus(), load_queries("test")
    finished = {}
    for name in todo:
        system = BUILDERS[name](corpus)
        run, latency = timed_run(system, queries)
        save_run(f"{name}_test", run, system.config | {"split": "test"}, None, latency)
        finished[name] = (system, run, latency)

    # Labels are loaded only after every ranking is final.
    qrels = load_qrels("test")
    for name, (system, run, latency) in finished.items():
        report = {
            "system": name,
            "config": system.config,
            **summarize(run, qrels),
            "latency": latency,
            "index_mb": system.index_bytes / 1e6,
            "machine": machine(),
            **state,
        }
        if name in PUBLISHED:
            difference = report["metrics"]["ndcg@10"] - PUBLISHED[name]
            report["harness_check"] = {
                "published_ndcg@10": PUBLISHED[name],
                "difference": difference,
                "within_tolerance": abs(difference) <= TOLERANCE,
            }
        reports[name].write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
