"""Blend each reranker with dense on DEV, with cross-validated weights.

Writes reports/blend_dev.json. The weight for a query is chosen on the four folds that do not
contain it, so the reported scores are held-out scores. No new model scores are needed: they
come from Kaggle.
"""

import json

from finrank.blend import FOLDS, WEIGHTS, best_weight, blend, cross_validate, make_folds
from finrank.data import load_qrels
from finrank.evaluate import holm, ndcg_at_10, per_query_scores, randomization_test, rank_documents
from finrank.rerank import CONFIG, SYSTEMS, load_scores, rerank
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import BASELINE
from finrank.systems import summarize

SEED = 0


def main() -> None:
    qrels = load_qrels("dev")
    dense = load_run(ROOT / "runs" / f"{BASELINE}_dev.trec")
    kaggle = {model: load_scores(model) for model in CONFIG["rerankers"]}
    query_ids = list(qrels)
    folds = make_folds(query_ids, seed=SEED)
    dense_scores = per_query_scores(dense, qrels)["ndcg@10"]

    systems, p_values = {}, {}
    for name, (model, depth) in SYSTEMS.items():

        def score(q: str, weight: float, model: str = model, depth: int = depth) -> float:
            mixed = blend(dense[q], kaggle[model][q], depth, weight)
            return ndcg_at_10(rank_documents(mixed), qrels[q])

        weight_of, fold_weights = cross_validate(query_ids, folds, score)
        run = {q: blend(dense[q], kaggle[model][q], depth, weight_of[q]) for q in query_ids}
        curve = {w: {q: score(q, w) for q in query_ids} for w in WEIGHTS}
        config = {
            "blend": "weight * z(reranker) + (1 - weight) * z(dense)",
            "first_stage": BASELINE,
            "reranker": CONFIG["rerankers"][model],
            "depth": depth,
            "folds": FOLDS,
            "fold_weights": fold_weights,
            "split": "dev",
        }
        save_run(f"blend-{name}_dev", run, config, seed=SEED, timing={})

        pure = {q: rerank(dense[q], kaggle[model][q], depth) for q in query_ids}
        pure_scores = per_query_scores(pure, qrels)["ndcg@10"]
        held_out = per_query_scores(run, qrels)["ndcg@10"]
        p_values[f"{name} vs dense"] = randomization_test(held_out, dense_scores)
        p_values[f"{name} vs pure reranker"] = randomization_test(held_out, pure_scores)
        means = {str(w): sum(s.values()) / len(s) for w, s in curve.items()}
        systems[name] = summarize(run, qrels) | {
            "fold_weights": fold_weights,
            "weight_on_all_dev": best_weight(curve, query_ids),
            "dense_ndcg@10": sum(dense_scores.values()) / len(dense_scores),
            "pure_reranker_ndcg@10": sum(pure_scores.values()) / len(pure_scores),
            "in_sample_curve": means,
        }

    report = {
        "split": "dev",
        "scores": "held out: each query uses a weight chosen without its own fold",
        "folds": FOLDS,
        "seed": SEED,
        "systems": systems,
        "tests": "nDCG@10, paired randomization test, Holm over all 12 comparisons",
        "p_value": p_values,
        "p_value_holm": holm(p_values),
    } | git_state()
    (ROOT / "reports" / "blend_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, row in systems.items():
        ci = row["ci95"]["ndcg@10"]
        print(
            f"{name:11} held-out {row['metrics']['ndcg@10']:.4f} ({ci[0]:.3f}-{ci[1]:.3f}) "
            f"pure {row['pure_reranker_ndcg@10']:.4f} dense {row['dense_ndcg@10']:.4f} "
            f"in-sample best {max(row['in_sample_curve'].values()):.4f} "
            f"weights {row['fold_weights']} "
            f"all {row['weight_on_all_dev']} p {report['p_value_holm'][f'{name} vs dense']:.4f} "
            f"{report['p_value_holm'][f'{name} vs pure reranker']:.4f}"
        )


if __name__ == "__main__":
    main()
