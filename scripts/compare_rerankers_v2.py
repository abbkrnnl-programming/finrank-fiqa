"""Compare rerankers and ensembles on DenseOn's DEV rankings, and choose the quality system.

Writes reports/v2_rerankers.json. The rules are in reports/v2_stage2_rules.md and
reports/v2_ensemble_rules.md. Weights are chosen by 5-fold cross-validation, so every score of a
mix is a held-out score. The model scores come from Kaggle.
"""

import json
from itertools import combinations
from typing import Any

import numpy as np

from finrank.blend import FOLDS, make_folds
from finrank.data import load_qrels
from finrank.ensemble import Mixer, overlap
from finrank.evaluate import Qrels, Run, holm, per_query_scores, randomization_test
from finrank.rerank import rerank
from finrank.rerank_v2 import ARTIFACT_DIR, CONFIG, DEPTH, SMALL_DEPTH, load_scores
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import SIGNIFICANCE, choose_quality, prefer_simpler
from finrank.systems import summarize

SEED = 0
FAST = "denseon"
SHORT = {"qwen3-reranker-4b": "qwen", "mxbai-rerank-large-v2": "mxbai", "bge-reranker-v2-m3": "bge"}


def ndcg_of(run: Run, qrels: Qrels) -> dict[str, float]:
    return per_query_scores(run, qrels)["ndcg@10"]


def mean(scores: dict[str, float]) -> float:
    return float(np.mean(list(scores.values())))


def analyse_failures(
    mixer: Mixer, pure: dict[str, dict[str, float]], folds: list[list[str]], qrels: Qrels
) -> dict[str, Any]:
    """Overlap of failures for every pair, next to the gain of mixing just these two."""
    fixable = {q for q in qrels if any(qrels[q].get(d, 0) > 0 for d in mixer.head[q])}
    failed = {name: {q for q, s in scores.items() if s == 0} for name, scores in pure.items()}
    pairs = {}
    for a, b in combinations(pure, 2):
        run, _, weights = mixer.cross_validate([a, b], folds)
        mixed, better = mean(ndcg_of(run, qrels)), max(mean(pure[a]), mean(pure[b]))
        pairs[f"{a} + {b}"] = {
            "all": overlap(failed[a], failed[b]),
            "fixable": overlap(failed[a] & fixable, failed[b] & fixable),
            "ndcg_correlation": float(
                np.corrcoef(list(pure[a].values()), list(pure[b].values()))[0, 1]
            ),
            "better_member_ndcg@10": better,
            "mix_ndcg@10": mixed,
            "gain": mixed - better,
            "weights_on_all_dev": weights,
        }
    return {
        "queries": len(qrels),
        "queries_without_relevant_candidate": len(qrels) - len(fixable),
        "all_four_fail": len(set.intersection(*failed.values())),
        "all_four_fail_fixable": len(set.intersection(*failed.values()) & fixable),
        "pairs": pairs,
    }


def main() -> None:
    qrels = load_qrels("dev")
    dense = load_run(ROOT / "runs" / f"{FAST}_dev.trec")
    kaggle = {SHORT[name]: load_scores(name) for name in CONFIG["rerankers"]}
    folds = make_folds(list(qrels), seed=SEED)
    groups = [list(g) for size in (1, 2, 3) for g in combinations(kaggle, size)]

    runs: dict[str, Run] = {}
    details: dict[str, dict[str, Any]] = {}
    failures = {}
    for depth in (SMALL_DEPTH, DEPTH):
        mixer = Mixer(dense, kaggle | {FAST: dense}, qrels, depth)
        pure = {FAST: ndcg_of(dense, qrels)}
        for name in kaggle:
            runs[f"{name}@{depth}"] = {q: rerank(dense[q], kaggle[name][q], depth) for q in qrels}
            details[f"{name}@{depth}"] = {"rerankers": [name], "depth": depth, "blended": False}
            pure[name] = ndcg_of(runs[f"{name}@{depth}"], qrels)
        for group in groups:
            name = "+".join([*group, FAST]) + f"@{depth}"
            runs[name], fold_weights, weights = mixer.cross_validate([*group, FAST], folds)
            details[name] = {
                "rerankers": group,
                "depth": depth,
                "blended": True,
                "weight_order": [*group, FAST],
                "fold_weights": fold_weights,
                "weights_on_all_dev": weights,
            }
        failures[f"top {depth}"] = analyse_failures(mixer, pure, folds, qrels)

    # Simplest first: fewer rerankers, smaller depth, pure before blended.
    simplicity = {n: (len(d["rerankers"]), d["depth"], d["blended"]) for n, d in details.items()}
    names = sorted(runs, key=simplicity.__getitem__)
    kaggle_meta = json.loads((ARTIFACT_DIR / "meta.json").read_text())
    for name in names:
        config = details[name] | {
            "first_stage": FAST,
            "models": {
                m: CONFIG["rerankers"][m] for m in SHORT if SHORT[m] in details[name]["rerankers"]
            },
            "folds": FOLDS,
            "split": "dev",
        }
        save_run(f"{name}_dev", runs[name], config, seed=SEED, timing={})

    fast = ndcg_of(dense, qrels)
    scores = {name: ndcg_of(runs[name], qrels) for name in names}
    ndcg = {name: mean(s) for name, s in scores.items()}
    p_values = {name: randomization_test(s, fast) for name, s in scores.items()}
    p_holm = holm(p_values)
    best = choose_quality(ndcg, p_holm, mean(fast))
    choice, against_best = None, {}
    if best is not None:
        kept = [n for n in names if ndcg[n] > mean(fast) and p_holm[n] < SIGNIFICANCE and n != best]
        against_best = holm({n: randomization_test(scores[best], scores[n]) for n in kept})
        choice = prefer_simpler(best, ndcg, against_best, simplicity)

    report = {
        "split": "dev",
        "scores": "mixes are held out: each query uses weights chosen without its own fold",
        "seed": SEED,
        "fast_system": FAST,
        "fast": summarize(dense, qrels),
        "systems": {name: details[name] | summarize(runs[name], qrels) for name in names},
        "tests": f"nDCG@10 against {FAST}, paired randomization test, Holm over all candidates",
        "p_value": p_values,
        "p_value_holm": p_holm,
        "best": best,
        "p_value_holm_against_best": against_best,
        "quality_system": choice,
        "failures": failures,
        "kaggle": {key: kaggle_meta[key] for key in ("git_hash", "gpu", "timing")},
    } | git_state()
    (ROOT / "reports" / "v2_rerankers.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{FAST:28} {mean(fast):.4f}")
    for name in names:
        low, high = report["systems"][name]["ci95"]["ndcg@10"]
        print(
            f"{name:28} {ndcg[name]:.4f} ({low:.3f}-{high:.3f}) p {p_holm[name]:.4f} "
            f"against best {against_best.get(name, float('nan')):.4f} "
            f"{details[name].get('fold_weights', '')} {details[name].get('weights_on_all_dev', '')}"
        )
    print("best:", best, "| choice:", choice)
    print(json.dumps(failures, indent=1))


if __name__ == "__main__":
    main()
