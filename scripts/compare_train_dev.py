"""Is TRAIN easier than DEV for DenseOn? Writes reports/v3_train_dev.json.

Easier questions would show up for every system. If DenseOn has learned TRAIN by heart, its lead
over BM25, which has learned nothing, would be larger on TRAIN than on DEV.
"""

import json
from typing import Any

import numpy as np

from finrank import bm25
from finrank.data import Qrels, load_corpus, load_qrels, load_queries
from finrank.evaluate import Run, bootstrap_ci, mean_scores, per_query_scores, rank_documents
from finrank.runs import ROOT, git_state, load_run
from finrank.systems import tuned_settings
from finrank.teacher import held_out_ids

CUTOFFS = (1, 5, 10, 20, 50, 100)
RESAMPLES = 10_000
SEED = 0


def difference_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """95% interval of mean(a) - mean(b) for two separate groups of queries."""
    rng = np.random.default_rng(SEED)
    means = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(RESAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def label_ranks(run: Run, qrels: Qrels, corpus: dict[str, str]) -> dict[str, Any]:
    """Where the labelled documents are. Rank 101 stands for 'not in the top 100'."""
    ranks, best = [], []
    for q, labels in qrels.items():
        order = {d: i for i, d in enumerate(rank_documents(run[q]), start=1)}
        found = [order.get(d, 101) for d, label in labels.items() if label > 0 and d in corpus]
        ranks += found
        best.append(min(found, default=101))
    return {
        "labels": len(ranks),
        "median_rank": float(np.median(ranks)),
        "median_rank_of_the_best_one_per_query": float(np.median(best)),
        "share_of_labels_in_top": {str(k): float(np.mean(np.array(ranks) <= k)) for k in CUTOFFS},
        "share_of_queries_with_one_in_top": {
            str(k): float(np.mean(np.array(best) <= k)) for k in CUTOFFS
        },
    }


def main() -> None:
    corpus = load_corpus()
    settings = tuned_settings()
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), settings["k1"], settings["b"])
    held_out = set(held_out_ids(load_queries("train")))
    systems: dict[str, dict[str, Any]] = {}
    ndcg: dict[str, dict[str, dict[str, float]]] = {"denseon": {}, "bm25": {}}
    for split in ("train", "dev"):
        qrels, queries = load_qrels(split), load_queries(split)
        runs = {
            "denseon": load_run(ROOT / "runs" / f"denseon_{split}.trec"),
            "bm25": bm25.search(index, list(corpus), queries),
        }
        per_query = float(np.mean([len(labels) for labels in qrels.values()]))
        systems[split] = {"queries": len(qrels), "labels_per_query": per_query}
        for name, run in runs.items():
            scores = per_query_scores(run, qrels)
            ndcg[name][split] = scores["ndcg@10"]
            systems[split][name] = {
                "metrics": mean_scores(scores),
                "ndcg@10_ci95": bootstrap_ci(scores["ndcg@10"]),
                "labelled_documents": label_ranks(run, qrels, corpus),
            }

    def values(name: str, split: str) -> np.ndarray:
        return np.array(list(ndcg[name][split].values()))

    lead = {s: values("denseon", s) - values("bm25", s) for s in ("train", "dev")}
    parts = {
        "held_out": [v for q, v in ndcg["denseon"]["train"].items() if q in held_out],
        "training": [v for q, v in ndcg["denseon"]["train"].items() if q not in held_out],
    }
    report = {
        "systems": systems,
        "train_minus_dev_ndcg@10": {
            name: {
                "difference": float(values(name, "train").mean() - values(name, "dev").mean()),
                "ci95": difference_ci(values(name, "train"), values(name, "dev")),
            }
            for name in ndcg
        },
        "denseon_lead_over_bm25": {
            "train": float(lead["train"].mean()),
            "dev": float(lead["dev"].mean()),
            "excess_on_train": float(lead["train"].mean() - lead["dev"].mean()),
            "excess_ci95": difference_ci(lead["train"], lead["dev"]),
        },
        "denseon_ndcg@10_on_train": {
            name: {"queries": len(v), "mean": float(np.mean(v))} for name, v in parts.items()
        },
        "seed": SEED,
    } | git_state()
    (ROOT / "reports" / "v3_train_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
