"""Fuse tuned BM25 with DenseOn on DEV, with a cross-validated alpha, and choose the fast system.

Writes reports/v2_fusion.json. The rule is in reports/v2_stage2_rules.md. The alpha for a query is
chosen on the four folds that do not contain it, so the reported scores are held-out scores.
"""

import json

import numpy as np

from finrank import bm25, dense, embedders, fusion
from finrank.blend import FOLDS, best_weight, cross_validate, make_folds
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import ndcg_at_10, per_query_scores, randomization_test, rank_documents
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import choose_fast
from finrank.systems import DEPTH, summarize, tuned_settings

SEED = 0
SINGLE, FUSED, KEYWORD = "denseon", "denseon-bm25", "bm25_tuned"


def find_candidates(queries: dict[str, str]) -> dict[str, fusion.Candidates]:
    """Top 100 of tuned BM25 and of DenseOn, merged, with both real scores for every document."""
    corpus, best = load_corpus(), tuned_settings()
    doc_ids, vectors, query_vectors = embedders.load_vectors(SINGLE)
    if doc_ids != list(corpus):
        raise ValueError("imported vectors do not match the corpus")
    index = bm25.build_index(bm25.tokenize(list(corpus.values())), best["k1"], best["b"])
    position = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    return {
        q: fusion.merge(
            bm25.search(index, doc_ids, {q: text}, DEPTH)[q],
            dense.search([q], query_vectors[q][None, :], doc_ids, vectors, DEPTH)[q],
            bm25.score_all(index, text, len(doc_ids)),
            vectors @ query_vectors[q],
            position,
        )
        for q, text in queries.items()
    }


def main() -> None:
    qrels, queries = load_qrels("dev"), load_queries("dev")
    query_ids = list(qrels)
    runs = {
        SINGLE: load_run(ROOT / "runs" / f"{SINGLE}_dev.trec"),
        KEYWORD: load_run(ROOT / "runs" / "bm25_dev.trec"),
    }
    candidates = find_candidates({q: queries[q] for q in query_ids})

    def fuse(q: str, alpha: float) -> dict[str, float]:
        return fusion.top(fusion.convex(candidates[q], alpha), DEPTH)

    curve = {
        a: {q: ndcg_at_10(rank_documents(fuse(q, a)), qrels[q]) for q in query_ids}
        for a in fusion.ALPHA_GRID
    }
    folds = make_folds(query_ids, seed=SEED)
    alpha_of, fold_alphas = cross_validate(
        query_ids, folds, lambda q, a: curve[a][q], fusion.ALPHA_GRID
    )
    runs[FUSED] = {q: fuse(q, alpha_of[q]) for q in query_ids}
    config = {
        "fusion": "alpha * z(DenseOn) + (1 - alpha) * z(BM25)",
        "bm25": tuned_settings(),
        "dense": embedders.CONFIG["embedders"][SINGLE],
        "folds": FOLDS,
        "fold_alphas": fold_alphas,
        "depth": DEPTH,
        "split": "dev",
    }
    save_run(f"{FUSED}_dev", runs[FUSED], config, seed=SEED, timing={})

    scores = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    systems = {name: summarize(run, qrels) for name, run in runs.items()}
    p_values = {
        other: {m: randomization_test(scores[FUSED][m], scores[other][m]) for m in scores[FUSED]}
        for other in (SINGLE, KEYWORD)
    }
    path = ROOT / "reports" / "v2_fusion_latency.json"  # needed only if the fusion is better
    p95 = json.loads(path.read_text())["latency"][FUSED]["p95_ms"] if path.exists() else None
    ndcg = {name: row["metrics"]["ndcg@10"] for name, row in systems.items()}
    report = {
        "split": "dev",
        "scores": "fusion is held out: each query uses an alpha chosen without its own fold",
        "seed": SEED,
        "systems": systems,
        "fold_alphas": fold_alphas,
        "alpha_on_all_dev": best_weight(curve, query_ids),
        "in_sample_curve": {str(a): float(np.mean(list(s.values()))) for a, s in curve.items()},
        "tests": "fusion against each system, paired randomization test, not corrected. "
        f"Only nDCG@10 against {SINGLE} decides.",
        "p_value": p_values,
        "fusion_p95_ms": p95,
    } | git_state()
    try:
        report["fast_system"] = choose_fast(SINGLE, FUSED, ndcg, p_values[SINGLE]["ndcg@10"], p95)
    except ValueError as reason:
        report["fast_system"] = None
        print("Not decided yet:", reason)
    (ROOT / "reports" / "v2_fusion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
