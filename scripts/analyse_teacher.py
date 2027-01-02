"""What the teacher scores on TRAIN look like, before any training.

Writes reports/v3_teacher_scores.json (numbers) and artifacts/v3_high_unlabelled.md (full texts,
not in git). "Score" is always Qwen's raw score, as in the filter: the z-scores of the blend cannot
be compared between questions.
"""

import json
from typing import Any

import numpy as np

from finrank import rerank_v2, teacher
from finrank.blend import blend
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import (
    Run,
    bootstrap_ci,
    holm,
    mean_scores,
    per_query_scores,
    randomization_test,
    rank_documents,
)
from finrank.runs import ROOT, git_state, load_run

SHOWN = 10
FEW = 5  # negatives per question
QWEN = "qwen3-reranker-4b"
BLEND_WEIGHT = 0.6  # Qwen's weight in the frozen v2 system


def values(run: Run) -> np.ndarray:
    return np.array([s for row in run.values() for s in row.values()])


def keep(run: Run, documents: dict[str, set[str]]) -> Run:
    return {q: {d: s for d, s in row.items() if d in documents[q]} for q, row in run.items()}


def drop(run: Run, documents: dict[str, set[str]]) -> Run:
    return {q: {d: s for d, s in row.items() if d not in documents[q]} for q, row in run.items()}


def describe(run: Run) -> dict[str, Any]:
    scores = values(run)
    points = np.percentile(scores, [10, 25, 50, 75, 90])
    return {
        "documents": len(scores),
        "mean": float(scores.mean()),
        "percentiles": dict(zip(("10", "25", "50", "75", "90"), points.tolist(), strict=True)),
        "share_above_0": float((scores > 0).mean()),
    }


def chance_higher(first: Run, second: Run) -> float:
    """How often a random score of the first is higher than one of the second. Ties count half."""
    a, b = values(first), np.sort(values(second))
    below, up_to = np.searchsorted(b, a, "left"), np.searchsorted(b, a, "right")
    return float((below + up_to).mean() / 2 / len(b))


def removed(unlabelled: Run, threshold: float) -> dict[str, Any]:
    count = int((values(unlabelled) > threshold).sum())
    total = len(values(unlabelled))
    return {"removed": count, "of": total, "share": count / total}


def effect(threshold: float, labelled: Run, groups: dict[str, Run]) -> dict[str, Any]:
    """What one threshold does to the questions that are trained on."""
    left = np.array([sum(s <= threshold for s in r.values()) for r in groups["all"].values()])
    return {
        "threshold": threshold,
        "unlabelled": {name: removed(run, threshold) for name, run in groups.items()},
        "labelled_above_it": float((values(labelled) > threshold).mean()),
        "negatives_left_per_question": {
            "mean": float(left.mean()),
            "median": float(np.median(left)),
            "questions_with_none": int((left == 0).sum()),
            f"questions_with_fewer_than_{FEW}": int((left < FEW).sum()),
        },
    }


def main() -> None:
    corpus, queries, qrels = load_corpus(), load_queries("train"), load_qrels("train")
    dense = load_run(ROOT / "runs" / "denseon_train.trec")
    scores = teacher.load_scores()
    held_out = teacher.held_out_ids(queries)
    training = sorted(queries.keys() - set(held_out))
    top = {q: set(rank_documents(dense[q])[: teacher.TOP]) for q in queries}
    labelled, unlabelled = teacher.split_by_label(scores, qrels)

    # 1. Labelled against unlabelled
    groups = {
        "labelled": labelled,
        "labelled_top20": keep(labelled, top),
        "labelled_rank_21_or_lower": drop(labelled, top),
        "unlabelled": unlabelled,
        "unlabelled_top20": keep(unlabelled, top),
        "unlabelled_random_from_21_to_100": drop(unlabelled, top),
    }

    # 2. The filter
    thresholds = teacher.filter_thresholds(labelled, held_out)
    trained = {
        name: {q: groups[group][q] for q in training}
        for name, group in {
            "all": "unlabelled",
            "top20": "unlabelled_top20",
            "random_from_21_to_100": "unlabelled_random_from_21_to_100",
        }.items()
    }
    effects = {
        str(p): effect(t, {q: labelled[q] for q in training}, trained)
        for p, t in thresholds.items()
    }

    # 3. The stopping rule of the plan: does the teacher beat DenseOn on the held-out questions?
    judged = {q: qrels[q] for q in held_out}
    runs = {
        name: {q: blend(dense[q], scores[q], teacher.TOP, w) for q in held_out}
        for name, w in {"denseon": 0.0, "teacher": BLEND_WEIGHT, "qwen_alone": 1.0}.items()
    }
    metrics = {name: per_query_scores(run, judged) for name, run in runs.items()}
    ndcg = {name: m["ndcg@10"] for name, m in metrics.items()}
    pairs = [("teacher", "denseon"), ("qwen_alone", "denseon"), ("teacher", "qwen_alone")]
    p_values = {f"{a} vs {b}": randomization_test(ndcg[a], ndcg[b]) for a, b in pairs}
    adjusted = holm(p_values)
    comparisons = {
        f"{a} vs {b}": {
            "difference": float(np.mean([ndcg[a][q] - ndcg[b][q] for q in held_out])),
            "ci95": bootstrap_ci({q: ndcg[a][q] - ndcg[b][q] for q in held_out}),
            "p": p_values[f"{a} vs {b}"],
            "p_holm": adjusted[f"{a} vs {b}"],
        }
        for a, b in pairs
    }

    # 4. Does Qwen score TRAIN differently from DEV? The top 20 only, because DEV has nothing else.
    dev_dense = load_run(ROOT / "runs" / "denseon_dev.trec")
    dev_top = {q: set(rank_documents(row)[: teacher.TOP]) for q, row in dev_dense.items()}
    dev = keep(rerank_v2.load_scores(QWEN), dev_top)
    dev_labelled, dev_unlabelled = teacher.split_by_label(dev, load_qrels("dev"))
    by_split = {
        "held_out": (groups["labelled_top20"], groups["unlabelled_top20"], held_out),
        "training": (groups["labelled_top20"], groups["unlabelled_top20"], training),
        "dev": (dev_labelled, dev_unlabelled, list(dev)),
    }
    top20 = {}
    for name, (yes, no, ids) in by_split.items():
        yes, no = {q: yes[q] for q in ids}, {q: no[q] for q in ids}
        top20[name] = {
            "labelled": describe(yes),
            "unlabelled": describe(no),
            "chance_labelled_is_higher": chance_higher(yes, no),
        }

    # 5. The highest unlabelled ones
    shown = teacher.highest(unlabelled, SHOWN)
    label_texts = {q: {corpus[d] for d in qrels[q] if d in corpus} for q, _, _ in shown}
    report = {
        "score": "raw score of Qwen3-Reranker-4B",
        "scores_by_group": {name: describe(run) for name, run in groups.items()},
        "chance_labelled_is_higher": {
            "all": chance_higher(labelled, unlabelled),
            "top20": chance_higher(groups["labelled_top20"], groups["unlabelled_top20"]),
        },
        "filter": {
            "source": f"labelled documents of the {len(held_out)} held-out questions",
            "source_documents": len(values({q: labelled[q] for q in held_out})),
            "counted_on": f"the {len(training)} training questions",
            "by_percentile": effects,
        },
        "held_out": {
            "metrics": {name: mean_scores(m) for name, m in metrics.items()},
            "comparisons": comparisons,
        },
        "top20_by_split": top20,
        "highest_unlabelled": [
            {
                "query_id": q,
                "doc_id": d,
                "score": s,
                "denseon_rank": rank_documents(dense[q]).index(d) + 1,
                "held_out": q in set(held_out),
                "same_text_as_a_labelled_document": corpus[d] in label_texts[q],
            }
            for q, d, s in shown
        ],
        "score_of_the_next_unlabelled": teacher.highest(unlabelled, SHOWN + 1)[-1][2],
        "seed": teacher.SEED,
    } | git_state()
    (ROOT / "reports" / "v3_teacher_scores.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        f"# The {SHOWN} unlabelled TRAIN documents with the highest teacher scores",
        "",
        "Written by `scripts/analyse_teacher.py`. Full texts, so this file is not in git. The "
        "score is Qwen's raw score. These are the most extreme cases, so they do not show how many "
        "unlabelled documents are good answers.",
    ]
    for i, row in enumerate(report["highest_unlabelled"], start=1):
        q, d = row["query_id"], row["doc_id"]
        text = "\n".join(f"> {line}" for line in corpus[d].splitlines())
        lines += [
            "",
            f"## {i}. {queries[q]}",
            "",
            f"Query `{q}`, document `{d}`. Score {row['score']:.2f}, DenseOn rank "
            f"{row['denseon_rank']}. Labelled documents of this question: {len(labelled[q])}.",
            "",
            text,
        ]
    (ROOT / "artifacts" / "v3_high_unlabelled.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
