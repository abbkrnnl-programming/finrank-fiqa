"""Compare dense alone with both rerankers at three depths on DEV. Writes reports/rerank_dev.json.

Reranker scores come from Kaggle (scripts/import_kaggle.py). Latency is measured separately,
by scripts/measure_latency.py.
"""

import json

from finrank.data import load_qrels
from finrank.evaluate import holm, per_query_scores, randomization_test
from finrank.rerank import CONFIG, SYSTEMS, load_scores, rerank
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import BASELINE
from finrank.systems import summarize


def main() -> None:
    qrels = load_qrels("dev")
    runs = {BASELINE: load_run(ROOT / "runs" / f"{BASELINE}_dev.trec")}
    kaggle = {model: load_scores(model) for model in CONFIG["rerankers"]}
    for system, (model, depth) in SYSTEMS.items():
        runs[system] = {q: rerank(d, kaggle[model][q], depth) for q, d in runs[BASELINE].items()}
        config = CONFIG["rerankers"][model] | {"depth": depth, "first_stage": BASELINE}
        save_run(f"{system}_dev", runs[system], config | {"split": "dev"}, seed=None, timing={})

    scores = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    p_values = {
        name: randomization_test(scores[name]["ndcg@10"], scores[BASELINE]["ndcg@10"])
        for name in SYSTEMS
    }
    report = {
        "split": "dev",
        "systems": {name: summarize(run, qrels) for name, run in runs.items()},
        "tests": "nDCG@10 against bge-small, paired randomization test",
        "p_value": p_values,
        "p_value_holm": holm(p_values),
    } | git_state()
    (ROOT / "reports" / "rerank_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, system in report["systems"].items():
        metrics = " ".join(f"{k} {v:.4f}" for k, v in system["metrics"].items())
        ci = system["ci95"]["ndcg@10"]
        p = report["p_value_holm"].get(name)
        print(f"{name:12} {metrics} CI {ci[0]:.3f}-{ci[1]:.3f} p_holm {p}")


if __name__ == "__main__":
    main()
