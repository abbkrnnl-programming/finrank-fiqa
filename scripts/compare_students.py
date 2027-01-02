"""The one comparison of the v3 students on DEV. Rules: reports/v3_plan.md, sections 7 and 8.

Writes reports/v3_dev.json and the tables in reports/v3_dev.md. Uses the latency of
reports/v3_latency.json if it is there.
"""

import json
from typing import Any

import numpy as np

from finrank import student_final as final
from finrank import student_runs as runs
from finrank.blend import make_folds
from finrank.data import load_qrels
from finrank.evaluate import Run, bootstrap_ci, kept_share, per_query_scores, rank_documents
from finrank.runs import ROOT, git_state, load_run
from finrank.student_data import DEV_DEPTH
from finrank.student_import import ARTIFACT_DIR

REPORTS = ROOT / "reports"
SEED = 0
DEPTHS = (20, 50)


def load_student_run(name: str, rows: dict[str, list[str]]) -> Run:
    scores = np.load(ARTIFACT_DIR / name / "dev.npy")
    return {
        q: dict(zip(docs, row.tolist(), strict=True))
        for (q, docs), row in zip(rows.items(), scores, strict=True)
    }


def describe(scores: final.Scores, mrr: list[final.Scores], dense: final.Scores) -> dict[str, Any]:
    difference = {q: scores[q] - dense[q] for q in dense}
    return {
        "ndcg@10": final.mean(scores),
        "ci95": bootstrap_ci(scores),
        "mrr@10": final.mean(final.average(mrr)),
        "minus_denseon": final.mean(difference),
        "minus_denseon_ci95": bootstrap_ci(difference),
        "better_than_denseon": int(sum(d > 1e-12 for d in difference.values())),
        "worse_than_denseon": int(sum(d < -1e-12 for d in difference.values())),
    }


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def write_tables(report: dict[str, Any]) -> None:
    lines = [
        "# v3 on DEV: the students against DenseOn and v2 quality",
        "",
        "Written by `scripts/compare_students.py` from the same numbers as `v3_dev.json`. 500 questions. "
        "Blended scores are held out (5-fold cross-validation). The finalist is the mean of 3 seeds.",
        "",
        "| System | nDCG@10 (95% CI) | MRR@10 | Minus DenseOn (95% CI) | Better / worse | Weight |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in report["systems"].items():
        low, high = row["ci95"]
        a, b = row["minus_denseon_ci95"]
        gain = f"{row['minus_denseon']:+.3f} ({a:+.3f} to {b:+.3f})" if name != "DenseOn" else ""
        counts = f"{row['better_than_denseon']} / {row['worse_than_denseon']}" if gain else ""
        weight = f"{row['weight_on_all_dev']:.2f}" if "weight_on_all_dev" in row else ""
        lines.append(
            f"| {name} | {row['ndcg@10']:.3f} ({low:.3f} to {high:.3f}) | {row['mrr@10']:.3f} "
            f"| {gain} | {counts} | {weight} |"
        )
    lines += [
        "",
        f"## The 8 planned tests of the finalist ({report['finalist']})",
        "",
        "| Comparison | Difference | p | p (Holm, 8) |",
        "|---|---|---|---|",
    ]
    for name, row in report["tests"].items():
        lines.append(
            f"| {name} | {row['difference']:+.3f} | {row['p']:.4f} | {row['p_holm']:.4f} |"
        )
    lines += [
        "",
        f"Chosen by the rules: **{report['chosen']}**.",
        "",
        "## Share of the teacher's gain that the finalist keeps",
        "",
        "| Form | Share | 95% interval |",
        "|---|---|---|",
    ]
    for name, row in report["kept_share"].items():
        low, high = percent(row["low"]), percent(row["high"])
        lines.append(f"| {name} | {percent(row['share'])} | {low} to {high} |")
    lines += ["", "## Success rules", "", "| Rule | Met |", "|---|---|"]
    words = {True: "yes", False: "no", None: "not measured yet"}
    lines += [f"| {k.replace('_', ' ')} | {words[v]} |" for k, v in report["verdicts"].items()]
    (REPORTS / "v3_dev.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    qrels = load_qrels("dev")
    dense_run = load_run(ROOT / "runs" / "denseon_dev.trec")
    quality_run = load_run(ROOT / "runs" / "qwen+denseon@20_dev.trec")
    rows = {q: rank_documents(dense_run[q])[:DEV_DEPTH] for q in sorted(dense_run)}
    folds = make_folds(list(qrels), seed=SEED)
    summary = json.loads((REPORTS / "v3_runs" / "summary.json").read_text())
    recipe, finalist = summary["choices"]["recipe"], summary["choices"]["finalist"]
    groups = {}
    for student in (runs.CONTROL, runs.FAST):
        groups[f"{student} untrained"] = [runs.run_name(student, None)]
        seeds = runs.SEEDS if student == finalist else runs.SEEDS[:1]
        groups[f"{student} trained"] = [runs.run_name(student, recipe, s) for s in seeds]

    dense, quality = final.ndcg(dense_run, qrels), final.ndcg(quality_run, qrels)
    systems: dict[str, dict[str, Any]] = {}
    for name, run, scores in (
        ("DenseOn", dense_run, dense),
        ("v2 quality", quality_run, quality),
    ):
        mrr = per_query_scores(run, qrels)["mrr@10"]
        systems[name] = describe(scores, [mrr], dense)
    table: dict[str, dict[final.Key, final.Scores]] = {}
    for group, names in groups.items():
        students = [load_student_run(name, rows) for name in names]
        table[group] = {}
        for depth in DEPTHS:
            held_out, weights, best = final.blended(dense_run, students, qrels, depth, folds)
            pure = [final.alone({q: dense_run[q] for q in qrels}, s, depth) for s in students]
            for form, result in (("alone", pure), ("blended", held_out)):
                per_seed = [per_query_scores(run, qrels) for run in result]
                scores = final.average([s["ndcg@10"] for s in per_seed])
                table[group][form, depth] = scores
                row = describe(scores, [s["mrr@10"] for s in per_seed], dense)
                row["ndcg@10_per_seed"] = [final.mean(s["ndcg@10"]) for s in per_seed]
                if form == "blended":
                    row |= {"fold_weights": weights, "weight_on_all_dev": best}
                systems[f"{group}, {form}@{depth}"] = row

    latency_file = REPORTS / "v3_latency.json"
    latency = json.loads(latency_file.read_text())["latency"] if latency_file.exists() else None
    p95 = {d: latency[f"{finalist}@{d}"]["p95_ms"] if latency else None for d in DEPTHS}
    mine, untrained = table[f"{finalist} trained"], table[f"{finalist} untrained"]
    chosen, tests = final.decide(
        lambda key: final.tests(mine, untrained, dense, quality, key), p95[50]
    )
    against_quality = {q: mine[chosen][q] - quality[q] for q in qrels}
    interval = bootstrap_ci(against_quality)
    report = {
        "split": "dev",
        "questions": len(qrels),
        "finalist": f"{finalist}, recipe {recipe}",
        "systems": systems,
        "tests": tests,
        "chosen": f"{chosen[0]}@{chosen[1]}",
        "chosen_minus_v2_quality": {"difference": final.mean(against_quality), "ci95": interval},
        "kept_share": {f"{f}@{d}": kept_share(s, quality, dense) for (f, d), s in mine.items()},
        "p95_ms": p95,
        "verdicts": final.verdicts(tests, chosen, interval[0], p95[chosen[1]]),
        "seed": SEED,
    } | git_state()
    (REPORTS / "v3_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    write_tables(report)
    print((REPORTS / "v3_dev.md").read_text(), interval)


if __name__ == "__main__":
    main()
