"""Compare the v2 embedders with bge-small on DEV, choose one, and check for memorization.

Writes reports/v2_embedders.json. Run scripts/measure_embedder_latency.py first. The rule is in
reports/v2_selection_rules.md. TRAIN scores are only a memorization check, never part of the choice.
"""

import json

import numpy as np

from finrank import dense, embedders
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.diagnosis import excess_lead
from finrank.evaluate import Run, holm, per_query_scores, randomization_test
from finrank.runs import ROOT, git_state, save_run
from finrank.selection import BASELINE, choose_embedder
from finrank.systems import load_vectors, summarize

DEPTH = 100


def baseline_runs(queries: dict[str, dict[str, str]]) -> dict[str, Run]:
    corpus = load_corpus()
    model, vectors = dense.load_model(), load_vectors(corpus)
    return {
        split: dense.search(
            list(texts),
            dense.encode_queries(model, list(texts.values())),
            list(corpus),
            vectors,
            DEPTH,
        )
        for split, texts in queries.items()
    }


def embedder_runs(name: str, queries: dict[str, dict[str, str]]) -> dict[str, Run]:
    doc_ids, vectors, query_vectors = embedders.load_vectors(name)
    runs = {}
    for split, texts in queries.items():
        rows = np.stack([query_vectors[q] for q in texts])
        runs[split] = dense.search(list(texts), rows, doc_ids, vectors, DEPTH)
    return runs


def main() -> None:
    latency = json.loads((ROOT / "reports" / "v2_embedder_latency.json").read_text())["latency"]
    train = load_queries("train")
    queries = {
        "dev": load_queries("dev"),
        "train": {q: train[q] for q in embedders.train_sample(train)},
    }
    labels = {split: load_qrels(split) for split in ("dev", "train")}
    qrels = {split: {q: labels[split][q] for q in texts} for split, texts in queries.items()}

    systems, scores = {}, {}
    for name in (BASELINE, *embedders.CONFIG["embedders"]):
        is_baseline = name == BASELINE
        runs = baseline_runs(queries) if is_baseline else embedder_runs(name, queries)
        config = dense.DOC_CONFIG if is_baseline else embedders.CONFIG["embedders"][name]
        for split, run in runs.items():
            if not (is_baseline and split == "dev"):  # that run exists since v1
                size = f"{split}{len(run)}" if split == "train" else split
                settings = config | {"split": split, "depth": DEPTH}
                save_run(f"{name}_{size}", run, settings, seed=embedders.TRAIN_SEED, timing={})
        systems[name] = {split: summarize(run, qrels[split]) for split, run in runs.items()}
        scores[name] = {s: per_query_scores(run, qrels[s])["ndcg@10"] for s, run in runs.items()}

    others = list(embedders.CONFIG["embedders"])
    p_values = {n: randomization_test(scores[n]["dev"], scores[BASELINE]["dev"]) for n in others}
    p_holm = holm(p_values)
    ndcg = {name: row["dev"]["metrics"]["ndcg@10"] for name, row in systems.items()}
    p95 = {name: latency[name]["p95_ms"] for name in others}
    report = {
        "systems": systems,
        "tests": "DEV nDCG@10 against bge-small, paired randomization test, Holm over 3",
        "p_value": p_values,
        "p_value_holm": p_holm,
        "p95_ms": p95,
        "chosen": choose_embedder(ndcg, p_holm, p95),
        "memorization": {name: excess_lead(scores[name], scores[BASELINE]) for name in others},
    } | git_state()
    (ROOT / "reports" / "v2_embedders.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, row in systems.items():
        dev, tr = (row[split]["metrics"]["ndcg@10"] for split in ("dev", "train"))
        print(f"{name:15} DEV {dev:.4f} TRAIN {tr:.4f} gap {tr - dev:+.4f} p {p_holm.get(name)}")
    print(json.dumps(report["memorization"], indent=1))
    print("chosen:", report["chosen"])


if __name__ == "__main__":
    main()
