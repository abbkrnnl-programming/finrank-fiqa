"""Compare bge-small with tuned BM25 on DEV. Writes reports/dev_comparison.json."""

import json

from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import holm, per_query_scores, randomization_test
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.systems import BUILDERS, machine, summarize, timed_run


def main() -> None:
    qrels = load_qrels("dev")
    system = BUILDERS["bge-small"](load_corpus())
    bge_run, latency = timed_run(system, load_queries("dev"))
    save_run("bge-small_dev", bge_run, system.config | {"split": "dev"}, seed=None, timing=latency)

    runs = {"bm25_tuned": load_run(ROOT / "runs" / "bm25_dev.trec"), "bge-small": bge_run}
    scores = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    p_values = {
        metric: randomization_test(scores["bge-small"][metric], scores["bm25_tuned"][metric])
        for metric in scores["bge-small"]
    }
    report = {
        "systems": {name: summarize(run, qrels) for name, run in runs.items()},
        "bge-small_vs_bm25_tuned": {"p_value": p_values, "p_value_holm": holm(p_values)},
        "machine": machine(),
    } | git_state()
    (ROOT / "reports" / "dev_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
