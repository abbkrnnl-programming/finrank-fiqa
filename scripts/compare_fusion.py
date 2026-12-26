"""Compare BM25, dense, RRF and convex fusion on DEV, and choose the first stage.

Writes reports/fusion_alpha_dev.json (the alpha curve) and reports/fusion_dev.json.

The rule for the first stage was fixed before any fusion score was seen. A reranker can only
reorder what it receives, so Recall@100 decides. The system with the highest Recall@100 is
used if it beats dense alone significantly (Holm-adjusted p < 0.05). Otherwise the simpler
system, dense alone, is used.
"""

import json

from finrank import fusion
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import holm, mean_scores, per_query_scores, randomization_test
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.systems import BUILDERS, DEPTH, candidate_search, machine, summarize, timed_run

BASELINE = "bge-small"


def choose_first_stage(recall: dict[str, float], p_holm: dict[str, float]) -> str:
    best = max(recall, key=recall.__getitem__)
    better = best != BASELINE and p_holm[f"{best} recall@100"] < 0.05
    return best if better else BASELINE


def main() -> None:
    qrels, queries, corpus = load_qrels("dev"), load_queries("dev"), load_corpus()
    search, _ = candidate_search(corpus)
    candidates = {query_id: search(text) for query_id, text in queries.items()}

    curve = []
    for alpha in fusion.ALPHA_GRID:
        run = {q: fusion.top(fusion.convex(c, alpha), DEPTH) for q, c in candidates.items()}
        curve.append({"alpha": alpha} | mean_scores(per_query_scores(run, qrels)))
    best_alpha = max(curve, key=lambda row: row["ndcg@10"])["alpha"]
    curve_report = {"split": "dev", "chosen_by": "ndcg@10", "best_alpha": best_alpha}
    (ROOT / "reports" / "fusion_alpha_dev.json").write_text(
        json.dumps(curve_report | {"curve": curve} | git_state(), indent=2) + "\n"
    )

    runs = {
        "bm25_tuned": load_run(ROOT / "runs" / "bm25_dev.trec"),
        BASELINE: load_run(ROOT / "runs" / "bge-small_dev.trec"),
    }
    latency = {}
    for name in ("rrf", "convex"):
        system = BUILDERS[name](corpus)
        runs[name], latency[name] = timed_run(system, queries)
        save_run(f"{name}_dev", runs[name], system.config | {"split": "dev"}, None, latency[name])

    scores = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    p_values = {
        f"{name} {metric}": randomization_test(values, scores[BASELINE][metric])
        for name in runs
        if name != BASELINE
        for metric, values in scores[name].items()
    }
    p_holm = holm(p_values)
    recall = {name: mean_scores(s)["recall@100"] for name, s in scores.items()}
    sizes = [len(c.doc_ids) for c in candidates.values()]
    # Without the cut at 100: the most that any fusion of these two lists could find.
    union_recall = sum(
        len(set(candidates[q].doc_ids) & labels.keys()) / len(labels) for q, labels in qrels.items()
    ) / len(qrels)
    report = {
        "split": "dev",
        "systems": {name: summarize(run, qrels) for name, run in runs.items()},
        "best_alpha": best_alpha,
        "tests_against": BASELINE,
        "p_value": p_values,
        "p_value_holm": p_holm,
        "union": {"mean_size": sum(sizes) / len(sizes), "recall": union_recall},
        "first_stage": choose_first_stage(recall, p_holm),
        "latency": latency,
        "machine": machine(),
    } | git_state()
    (ROOT / "reports" / "fusion_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
