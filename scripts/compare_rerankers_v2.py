"""Compare rerankers and ensembles on DenseOn's DEV rankings, and choose the quality system.

Writes reports/v2_rerankers.json, the tables in reports/v2_rerankers.md, and the frozen system in
reports/v2_final.json. The rules are in reports/v2_stage2_rules.md and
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


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation. There are no ties here."""
    ranks = [np.argsort(np.argsort(values)) for values in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])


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
    gains = [pair["gain"] for pair in pairs.values()]
    return {
        "queries": len(qrels),
        "queries_without_relevant_candidate": len(qrels) - len(fixable),
        "all_four_fail": len(set.intersection(*failed.values())),
        "all_four_fail_fixable": len(set.intersection(*failed.values()) & fixable),
        "pairs": pairs,
        "spearman_with_gain": {
            "overlap_all": spearman([p["all"]["jaccard"] for p in pairs.values()], gains),
            "overlap_fixable": spearman([p["fixable"]["jaccard"] for p in pairs.values()], gains),
            "ndcg_correlation": spearman([p["ndcg_correlation"] for p in pairs.values()], gains),
        },
    }


def write_tables(report: dict[str, Any]) -> None:
    """The same numbers as in the JSON, for reading."""
    fast = report["fast"]
    low, high = fast["ci95"]["ndcg@10"]
    lines = [
        "# v2 rerankers and ensembles on DEV",
        "",
        "Written by `scripts/compare_rerankers_v2.py` from the same numbers as `v2_rerankers.json`. "
        "500 queries, held-out scores for every mix. Weights are the best ones on all of DEV, in the "
        "order of the name.",
        "",
        "| System | nDCG@10 (95% CI) | MRR@10 | p against DenseOn (Holm, 20) "
        "| p against the best (Holm) | Weights |",
        "|---|---|---|---|---|---|",
        f"| {FAST} | {fast['metrics']['ndcg@10']:.3f} ({low:.3f} to {high:.3f}) "
        f"| {fast['metrics']['mrr@10']:.3f} | | | |",
    ]
    for name, row in report["systems"].items():
        low, high = row["ci95"]["ndcg@10"]
        against = report["p_value_holm_against_best"].get(name)
        weights = " / ".join(f"{w:.2f}" for w in row.get("weights_on_all_dev", []))
        mark = "**" if name == report["quality_system"] else ""
        note = "best" if name == report["best"] else (f"{against:.3f}" if against else "")
        lines.append(
            f"| {mark}{name}{mark} | {row['metrics']['ndcg@10']:.3f} ({low:.3f} to {high:.3f}) "
            f"| {row['metrics']['mrr@10']:.3f} | {report['p_value_holm'][name]:.4f} "
            f"| {note} | {weights} |"
        )
    lines += ["", f"Chosen by the rules: **{report['quality_system'] or FAST}**.", ""]
    for depth, result in report["failures"].items():
        lines += [
            f"## Failures on the {depth}",
            "",
            "A failure is a query with no relevant document in the top 10. For "
            f"{result['queries_without_relevant_candidate']} of {result['queries']} queries the "
            f"{depth} holds no relevant document, so no reranker can fix them. All four systems fail "
            f"together on {result['all_four_fail']} queries, {result['all_four_fail_fixable']} of "
            "them fixable.",
            "",
            "| Pair | Fails: first / second / both | Overlap | Fixable: first / second / both "
            "| Overlap, fixable | Correlation of nDCG@10 | Mix | Gain over the better one |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, pair in result["pairs"].items():
            cells = []
            for kind in ("all", "fixable"):
                o = pair[kind]
                cells.append(f"{o['first_fails']} / {o['second_fails']} / {o['both_fail']}")
                cells.append(f"{o['jaccard']:.2f}")
            lines.append(
                f"| {name} | {' | '.join(cells)} | {pair['ndcg_correlation']:.2f} "
                f"| {pair['mix_ndcg@10']:.3f} | {pair['gain']:+.3f} |"
            )
        rho = result["spearman_with_gain"]
        lines += [
            "",
            f"Spearman correlation with the gain, over only 6 pairs: overlap {rho['overlap_all']:+.2f}, "
            f"fixable overlap {rho['overlap_fixable']:+.2f}, nDCG@10 correlation "
            f"{rho['ndcg_correlation']:+.2f}.",
            "",
        ]
    (ROOT / "reports" / "v2_rerankers.md").write_text("\n".join(lines))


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

    write_tables(report)
    final: dict[str, Any] = {"split": "dev", "fast_system": FAST, "quality_system": choice}
    if choice is not None:
        final |= {
            "depth": details[choice]["depth"],
            "rerankers": [m for m in SHORT if SHORT[m] in details[choice]["rerankers"]],
            "weight_order": details[choice].get("weight_order", details[choice]["rerankers"]),
            "weights": details[choice].get("weights_on_all_dev", [1.0]),
            "weights_from": "best on all DEV queries",
        }
    final |= {"chosen_by": ["v2_stage2_rules.md", "v2_ensemble_rules.md"]} | git_state()
    (ROOT / "reports" / "v2_final.json").write_text(json.dumps(final, indent=2) + "\n")

    print(f"{FAST:28} {mean(fast):.4f}")
    for name in names:
        low, high = report["systems"][name]["ci95"]["ndcg@10"]
        print(
            f"{name:28} {ndcg[name]:.4f} ({low:.3f}-{high:.3f}) p {p_holm[name]:.4f} "
            f"against best {against_best.get(name, float('nan')):.4f} "
            f"{details[name].get('fold_weights', '')} {details[name].get('weights_on_all_dev', '')}"
        )
    print("best:", best, "| choice:", choice)


if __name__ == "__main__":
    main()
