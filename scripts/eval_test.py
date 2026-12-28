"""Evaluate finished systems on TEST, each one only once, and compare the final ones with dense.

This is the only program that may load test labels. The systems were fixed on DEV before their
test scores were seen: the rerankers by reports/final_choice.json, which must be committed.
A system that already has a test report is never evaluated again, and the comparison
(reports/test_comparison.json) is made only once.

Reranked systems use the Kaggle scores, because scoring all test queries on this Mac would
take hours. Their latency is in reports/latency.json.
"""

import json
import subprocess
import sys

from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import Qrels, Run, holm, per_query_scores, randomization_test
from finrank.rerank import CONFIG, load_scores, rerank
from finrank.rerank import SYSTEMS as RERANKED
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import BASELINE, SIGNIFICANCE
from finrank.systems import BUILDERS, machine, summarize, timed_run

SYSTEMS = ("bm25_default", "bm25_tuned", BASELINE)
FUSION = ("rrf", "convex")
# Published test nDCG@10, only to check that this pipeline is correct. Never a tuning target.
PUBLISHED = {"bm25_default": 0.236, "bge-small": 0.403}
TOLERANCE = 0.015


def chosen_systems() -> list[str]:
    """The systems chosen on DEV, without dense alone, which has been evaluated already."""
    path = ROOT / "reports" / "final_choice.json"
    if subprocess.check_output(["git", "status", "--porcelain", "--", path], cwd=ROOT):
        sys.exit("Commit reports/final_choice.json first: the choice must come before the test.")
    choice = json.loads(path.read_text())
    return sorted({choice["best_quality"], choice["best_under_500ms"]} - {BASELINE})


def compare_with_dense(runs: dict[str, Run], qrels: Qrels) -> dict[str, dict[str, object]]:
    """Paired tests with one Holm correction. Recall@100 only where it can change."""
    baseline = per_query_scores(runs[BASELINE], qrels)
    p_values, rows = {}, {}
    for name, run in runs.items():
        if name == BASELINE:
            continue
        for metric, scores in per_query_scores(run, qrels).items():
            if metric == "recall@100" and name not in FUSION:
                continue
            differences = [scores[q] - baseline[metric][q] for q in qrels]
            key = f"{name} {metric}"
            p_values[key] = randomization_test(scores, baseline[metric])
            rows[key] = {
                "difference": float(sum(differences) / len(differences)),
                "wins": int(sum(d > 1e-12 for d in differences)),
                "losses": int(sum(d < -1e-12 for d in differences)),
                "p_value": p_values[key],
            }
    for key, p in holm(p_values).items():
        rows[key] |= {"p_value_holm": p, "significant": p < SIGNIFICANCE}
    return rows


def main() -> None:
    comparison = ROOT / "reports" / "test_comparison.json"
    if comparison.exists():
        sys.exit("Every system has already been evaluated on TEST.")
    state = git_state()
    if state["code_modified"]:
        sys.exit("Commit the code first, so the results belong to a known version.")
    chosen = chosen_systems()
    reports = {
        name: ROOT / "reports" / f"test_{name}.json" for name in (*SYSTEMS, *FUSION, *chosen)
    }
    todo = [name for name in reports if not reports[name].exists()]

    corpus, queries = load_corpus(), load_queries("test")
    finished = {}
    for name in todo:
        if name in RERANKED:
            model, depth = RERANKED[name]
            first_stage, scores = (
                load_run(ROOT / "runs" / f"{BASELINE}_test.trec"),
                load_scores(model),
            )
            run = {q: rerank(first_stage[q], scores[q], depth) for q in queries}
            config = CONFIG["rerankers"][model] | {"depth": depth, "first_stage": BASELINE}
            index_bytes, latency = None, {}
        else:
            system = BUILDERS[name](corpus)
            run, latency = timed_run(system, queries)
            config, index_bytes = system.config, system.index_bytes
        save_run(f"{name}_test", run, config | {"split": "test"}, None, latency)
        finished[name] = (config, index_bytes, run, latency)

    # Labels are loaded only after every ranking is final.
    qrels = load_qrels("test")
    for name, (config, index_bytes, run, latency) in finished.items():
        report = {
            "system": name,
            "config": config,
            **summarize(run, qrels),
            "latency": latency or "see reports/latency.json",
            "index_mb": index_bytes / 1e6 if index_bytes else "same as bge-small",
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
        print(name, report["metrics"], report["ci95"])

    runs = {n: load_run(ROOT / "runs" / f"{n}_test.trec") for n in (BASELINE, *FUSION, *chosen)}
    result = {
        "tests_against": BASELINE,
        "queries": len(qrels),
        "comparisons": compare_with_dense(runs, qrels),
    } | state
    comparison.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
