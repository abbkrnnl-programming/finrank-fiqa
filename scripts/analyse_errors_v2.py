"""Show single DEV queries where the frozen v2 quality system does badly, for a person to judge.

Writes reports/v2_errors.json and reports/v2_errors.md with short excerpts, and the same with full
texts to artifacts/v2_errors_full.md, which is not in git. Verdicts are written by a person in
reports/v2_error_verdicts.json; this script only adds empty ones and copies them into the reports.
DEV only. It changes nothing about the system.
"""

import json
from dataclasses import asdict
from typing import Any

import numpy as np

from finrank.data import load_corpus, load_qrels, load_queries
from finrank.errors import (
    MAX_WORDS,
    Row,
    add_missing_verdicts,
    excerpt,
    explain,
    fixable_queries,
    lowest_fixable,
    most_hurt,
    perfect_reranker,
)
from finrank.evaluate import per_query_scores, rank_documents
from finrank.rerank_v2 import final_system, load_scores
from finrank.runs import ROOT, git_state, load_run

COUNT = 10
TOP = 5
REPORTS = ROOT / "reports"
VERDICTS = REPORTS / "v2_error_verdicts.json"
FULL = ROOT / "artifacts" / "v2_errors_full.md"
HEADER = [
    "| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |",
    "|---|---|---|---|---|---|---|---|",
]


def with_z(score: float | None, z: float | None, digits: int) -> str:
    if score is None:
        return "-"
    return f"{score:.{digits}f}" + (f" ({z:+.2f})" if z is not None else "")


def table(rows: list[Row], corpus: dict[str, str]) -> list[str]:
    lines = list(HEADER)
    for r in rows:
        cells = [
            str(r.rank_before or "over 100"),
            str(r.rank_after or "over 100"),
            f"`{r.doc_id}`",
            "yes" if r.labelled else "",
            with_z(r.dense, r.dense_z, 3),
            with_z(r.reranker, r.reranker_z, 2),
            "-" if r.final is None else f"{r.final:+.2f}",
            excerpt(corpus.get(r.doc_id, "(empty document)")),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return [*lines, ""]


def section(
    number: int, case: dict[str, Any], corpus: dict[str, str], verdict: str, full: bool
) -> list[str]:
    parts = {name: [Row(**row) for row in case[name]] for name in ("before", "after", "labelled")}
    lines = [
        f"### {number}. {case['question']}",
        "",
        f"Query `{case['query_id']}`. nDCG@10: DenseOn {case['ndcg_before']:.3f}, "
        f"final {case['ndcg_after']:.3f}, perfect order of the top 20 {case['ndcg_perfect']:.3f}.",
        "",
        f"**Top {TOP} before reranking (DenseOn)**",
        "",
        *table(parts["before"], corpus),
        f"**Top {TOP} after reranking**",
        "",
        *table(parts["after"], corpus),
        "**Labelled documents**",
        "",
        *table(parts["labelled"], corpus),
    ]
    if full:
        for doc_id in dict.fromkeys(row.doc_id for rows in parts.values() for row in rows):
            text = corpus.get(doc_id, "(empty document)")
            quoted = [f"> {line}".rstrip() for line in text.splitlines()]
            lines += [f"**Full text of `{doc_id}`**", "", *quoted, ""]
    return [*lines, f"**Verdict:** {verdict}".rstrip(), ""]


def write(
    report: dict[str, Any], corpus: dict[str, str], verdicts: dict[str, str], full: bool
) -> str:
    ndcg, counts, ties = report["ndcg@10"], report["counts"], report["ties"]
    depth = report["depth"]
    texts = "Full texts" if full else f"Texts are cut after {MAX_WORDS} words"
    lines = [
        f"# Errors of {report['system']} on DEV",
        "",
        "Written by `scripts/analyse_errors_v2.py` from the same numbers as `v2_errors.json`. "
        f"{texts}. The queries were picked because they went badly, so they say nothing about how "
        "common a kind of error is.",
        "",
        f"| {report['queries']} DEV queries | nDCG@10 |",
        "|---|---|",
        f"| DenseOn | {ndcg['before']:.3f} |",
        f"| Final system | {ndcg['after']:.3f} |",
        f"| Perfect reranker of DenseOn's top {depth} | {ndcg['perfect']:.3f} |",
        "",
        f"Reranking made {counts['better']} queries better, {counts['worse']} worse and left "
        f"{counts['same']} the same. For {counts['no_labelled_candidate']} queries the top "
        f"{depth} holds no labelled document, so no reranker can help there.",
        "",
        "**How to read the tables.** Each document has its raw score from both models. In brackets "
        f"is the z-score within the query's top {depth}. "
        f"Final = {report['weights']['qwen']} * z(Qwen) + {report['weights']['denseon']} * "
        "z(DenseOn). `-` means that the system did not use a score: Qwen reorders only the top "
        f"{depth}, and DenseOn's list ends at 100.",
        "",
        "Verdicts go into `reports/v2_error_verdicts.json`. Running the script again copies them "
        "here and never changes them.",
        "",
    ]
    titles = {
        "hurt": f"The {COUNT} queries that reranking hurt most",
        "lowest": f"The {COUNT} lowest scores with a labelled document in the top {depth}",
    }
    rules = {
        "hurt": "Largest loss of nDCG@10 against DenseOn first; among equals, the lowest final "
        "score, then the lowest query id.",
        "lowest": "Lowest final nDCG@10 first; among equals, the largest loss against DenseOn, "
        "then the lowest query id. Queries of the first list are left out.",
    }
    number = 0
    for name, title in titles.items():
        lines += [f"## {title}", "", rules[name]]
        if ties[name]:
            left_out = ", ".join(f"`{q}`" for q in ties[name])
            lines += ["", f"Just as bad as the last one, but left out by the tie rule: {left_out}."]
        lines.append("")
        for case in report["lists"][name]:
            number += 1
            lines += section(number, case, corpus, verdicts[case["query_id"]], full)
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    final = final_system()
    depth, weights = final["depth"], dict(zip(final["weight_order"], final["weights"], strict=True))
    if list(weights) != ["qwen", "denseon"] or len(final["rerankers"]) != 1:
        raise SystemExit("This report is written for one reranker mixed with DenseOn.")
    qrels, queries, corpus = load_qrels("dev"), load_queries("dev"), load_corpus()
    dense = load_run(ROOT / "runs" / f"{final['fast_system']}_dev.trec")
    qwen = load_scores(final["rerankers"][0])

    cases = {q: explain(dense[q], qwen[q], qrels[q], depth, weights["qwen"]) for q in qrels}
    # The frozen system must give the rankings that were saved when it was chosen.
    saved = load_run(ROOT / "runs" / f"{final['quality_system']}_dev.trec")
    for q, rows in cases.items():
        if [d for d in rows if rows[d].rank_after] != rank_documents(saved[q]):
            raise SystemExit(f"query {q}: the ranking differs from the saved run")

    before, after = (per_query_scores(run, qrels)["ndcg@10"] for run in (dense, saved))
    perfect = perfect_reranker(dense, qrels, depth)
    fixable = fixable_queries(dense, qrels, depth)
    everyone = len(qrels)
    hurt_order = most_hurt(before, after, everyone)
    hurt = hurt_order[:COUNT]
    lowest_order = lowest_fixable(before, after, fixable, set(hurt), everyone)
    lowest = lowest_order[:COUNT]
    change = {q: round(float(after[q] - before[q]), 9) for q in qrels}

    def case(q: str) -> dict[str, Any]:
        rows = list(cases[q].values())
        old = sorted((r for r in rows if r.rank_before), key=lambda r: r.rank_before)
        return {
            "query_id": q,
            "question": queries[q],
            "ndcg_before": before[q],
            "ndcg_after": after[q],
            "ndcg_perfect": perfect[q],
            "before": [asdict(r) for r in old[:TOP]],
            "after": [asdict(r) for r in rows[:TOP]],
            "labelled": [asdict(r) for r in rows if r.labelled],
        }

    report = {
        "split": "dev",
        "system": final["quality_system"],
        "depth": depth,
        "weights": weights,
        "queries": everyone,
        "ndcg@10": {
            name: float(np.mean(list(scores.values())))
            for name, scores in (("before", before), ("after", after), ("perfect", perfect))
        },
        "counts": {
            "better": sum(c > 0 for c in change.values()),
            "worse": sum(c < 0 for c in change.values()),
            "same": sum(c == 0 for c in change.values()),
            "no_labelled_candidate": everyone - len(fixable),
        },
        "ties": {
            "hurt": [q for q in hurt_order[COUNT:] if change[q] == change[hurt[-1]]],
            "lowest": [
                q for q in lowest_order[COUNT:] if round(after[q] - after[lowest[-1]], 9) == 0
            ],
        },
        "lists": {"hurt": [case(q) for q in hurt], "lowest": [case(q) for q in lowest]},
    } | git_state()

    old_verdicts = json.loads(VERDICTS.read_text()) if VERDICTS.exists() else {}
    verdicts = add_missing_verdicts(old_verdicts, hurt + lowest)
    VERDICTS.write_text(json.dumps(verdicts, indent=2, ensure_ascii=False) + "\n")
    (REPORTS / "v2_errors.json").write_text(json.dumps(report, indent=2) + "\n")
    (REPORTS / "v2_errors.md").write_text(write(report, corpus, verdicts, full=False))
    FULL.write_text(write(report, corpus, verdicts, full=True))
    print(report["ndcg@10"], report["counts"], report["ties"])
    print("hurt:", hurt, "\nlowest:", lowest)


if __name__ == "__main__":
    main()
