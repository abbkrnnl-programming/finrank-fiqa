"""Evaluate finished systems on TEST, each one only once, and compare the final ones with dense.

This is the only program that may load test labels. The systems were fixed on DEV before their
test scores were seen: the rerankers by reports/final_choice.json, which must be committed.
A system that already has a test report is never evaluated again, and the comparison
(reports/test_comparison.json) is made only once.

Reranked systems use the Kaggle scores, because scoring all test queries on this Mac would
take hours. Their latency is in reports/latency.json.

With --v2 it evaluates the two systems frozen in reports/v2_final.json, by reports/v2_test_plan.md,
also only once. With --v3 it evaluates the v3 finalist of reports/v3_final.json, by
reports/v3_test_plan.md, also only once. There the reranker runs on this Mac.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finrank.blend import blend
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.evaluate import (
    Qrels,
    Run,
    bootstrap_ci,
    holm,
    per_query_scores,
    randomization_test,
    rank_documents,
)
from finrank.rerank import CONFIG, load_scores, rerank
from finrank.rerank import SYSTEMS as RERANKED
from finrank.rerank_v2 import TEST_ARTIFACT_DIR
from finrank.rerank_v2 import load_scores as load_v2_scores
from finrank.runs import ROOT, git_state, load_run, save_run
from finrank.selection import BASELINE, SIGNIFICANCE
from finrank.student_final import average, mean
from finrank.student_import import ARTIFACT_DIR as STUDENTS
from finrank.student_runs import score_rows
from finrank.students import load_student
from finrank.systems import BUILDERS, machine, summarize, timed_run

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

SYSTEMS = ("bm25_default", "bm25_tuned", BASELINE)
FUSION = ("rrf", "convex")
V1_QUALITY = "bge-m3@100"
# Published test nDCG@10, only to check that this pipeline is correct. Never a tuning target.
PUBLISHED = {"bm25_default": 0.236, "bge-small": 0.403}
TOLERANCE = 0.015


def chosen_systems() -> list[str]:
    """The systems chosen on DEV, without dense alone, which has been evaluated already."""
    path = ROOT / "reports" / "final_choice.json"
    if subprocess.check_output(["git", "status", "--porcelain", "--", path], cwd=ROOT):
        sys.exit("Commit reports/final_choice.json first: the choice must come before the test.")
    choice = json.loads(path.read_text())
    return sorted({choice["best_quality"], choice["best_under_500ms"]} - {BASELINE})


def require_committed(path: Path) -> None:
    """The choice and the plan must come before the test."""
    tracked = subprocess.check_output(["git", "ls-files", "--", path], cwd=ROOT)
    if not tracked or subprocess.check_output(
        ["git", "status", "--porcelain", "--", path], cwd=ROOT
    ):
        sys.exit(f"Commit reports/{path.name} first: it must come before the test.")


def paired(scores: dict[str, float], reference: dict[str, float]) -> dict[str, object]:
    differences = [scores[q] - reference[q] for q in reference]
    return {
        "difference": float(sum(differences) / len(differences)),
        "wins": int(sum(d > 1e-12 for d in differences)),
        "losses": int(sum(d < -1e-12 for d in differences)),
        "p_value": randomization_test(scores, reference),
    }


def add_holm(rows: dict[str, dict[str, object]]) -> dict[str, dict[str, object]]:
    """One correction over all rows."""
    for key, p in holm({key: row["p_value"] for key, row in rows.items()}).items():
        rows[key] |= {"p_value_holm": p, "significant": p < SIGNIFICANCE}
    return rows


def compare_with_dense(runs: dict[str, Run], qrels: Qrels) -> dict[str, dict[str, object]]:
    """Paired tests with one Holm correction. Recall@100 only where it can change."""
    baseline = per_query_scores(runs[BASELINE], qrels)
    rows = {}
    for name, run in runs.items():
        if name == BASELINE:
            continue
        for metric, scores in per_query_scores(run, qrels).items():
            if metric == "recall@100" and name not in FUSION:
                continue
            rows[f"{name} {metric}"] = paired(scores, baseline[metric])
    return add_holm(rows)


def compare_v2(
    runs: dict[str, Run], qrels: Qrels, fast: str, quality: str
) -> dict[str, dict[str, object]]:
    """The comparisons of reports/v2_test_plan.md, with one Holm correction."""
    ranking = ("ndcg@10", "mrr@10")
    plan = [
        (quality, fast, ranking),
        (fast, BASELINE, (*ranking, "recall@100")),
        (quality, V1_QUALITY, ranking),
    ]
    scores = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    return add_holm(
        {
            f"{name} vs {other} {metric}": paired(scores[name][metric], scores[other][metric])
            for name, other, metrics in plan
            for metric in metrics
        }
    )


def main_v2() -> None:
    reports = ROOT / "reports"
    comparison = reports / "v2_test_comparison.json"
    if comparison.exists():
        sys.exit("The v2 systems have already been evaluated on TEST.")
    for name in ("v2_final.json", "v2_test_plan.md"):
        require_committed(reports / name)
    state = git_state()
    if state["code_modified"]:
        sys.exit("Commit the code first, so the results belong to a known version.")
    final = json.loads((reports / "v2_final.json").read_text())
    fast, quality, depth = final["fast_system"], final["quality_system"], final["depth"]
    (reranker,), (weight, _) = final["rerankers"], final["weights"]

    first_stage = load_run(ROOT / "runs" / f"{fast}_test.trec")
    scores = load_v2_scores(reranker, TEST_ARTIFACT_DIR, "pairs_v2_test.json")
    run = {q: blend(first_stage[q], scores[q], depth, weight) for q in first_stage}
    save_run(f"{quality}_test", run, final | {"split": "test"}, None, {})

    # Labels are loaded only after every ranking is final.
    qrels = load_qrels("test")
    if first_stage.keys() != qrels.keys():
        sys.exit("The run and the labels do not have the same queries.")
    runs = {fast: first_stage, quality: run}
    for name, ranking in runs.items():
        report = {"system": name, **summarize(ranking, qrels), **state}
        (reports / f"test_{name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, report["metrics"], report["ci95"])
    runs |= {n: load_run(ROOT / "runs" / f"{n}_test.trec") for n in (BASELINE, V1_QUALITY)}
    result = {
        "plan": "v2_test_plan.md",
        "queries": len(qrels),
        "comparisons": compare_v2(runs, qrels, fast, quality),
    } | state
    comparison.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def load_v3_model(final: dict[str, Any], group: str, name: str) -> "CrossEncoder":
    """The published model, with our weights if this run was trained."""
    from safetensors.torch import load_file

    model = load_student(final["model"])
    if group == "trained":
        path = STUDENTS / name / "weights.safetensors"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != final["trained"]["weights_sha256"][name]:
            sys.exit(f"{name}: these are not the frozen weights.")
        model.load_state_dict(load_file(path))
    return model.eval()


def rank_v3(
    final: dict[str, Any], first_stage: Run, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, list[Run]]:
    """Score DenseOn's top documents with every model and blend. Loads no labels."""
    depth = final["depth"]
    rows = {q: rank_documents(first_stage[q])[:depth] for q in queries}
    data = {"queries": queries, "corpus": corpus}
    runs: dict[str, list[Run]] = {}
    for group in ("trained", "untrained"):
        runs[group] = []
        for name in final[group]["runs"]:
            scores = score_rows(load_v3_model(final, group, name), data, rows)
            run = {
                q: blend(
                    first_stage[q],
                    dict(zip(docs, row.tolist(), strict=True)),
                    depth,
                    final[group]["weight"],
                )
                for (q, docs), row in zip(rows.items(), scores, strict=True)
            }
            runs[group].append(run)
            print("scored", name, flush=True)
    return runs


def compare_v3(
    runs: dict[str, list[Run]], qrels: Qrels
) -> tuple[dict[str, Any], dict[str, dict[str, object]]]:
    """Scores and the four tests of reports/v3_test_plan.md. Several seeds are averaged."""
    per_seed = {
        name: [per_query_scores(run, qrels) for run in group] for name, group in runs.items()
    }
    metrics = ("ndcg@10", "mrr@10")
    scores = {
        n: {m: average([s[m] for s in rows]) for m in metrics} for n, rows in per_seed.items()
    }
    systems = {
        name: {
            "metrics": {m: mean(values[m]) for m in metrics},
            "ci95": {m: bootstrap_ci(values[m]) for m in metrics},
            "ndcg@10_per_seed": [mean(s["ndcg@10"]) for s in per_seed[name]],
        }
        for name, values in scores.items()
    }
    rows = {}
    for other in ("denseon", "untrained"):
        for m in metrics:
            difference = {q: scores["trained"][m][q] - scores[other][m][q] for q in qrels}
            rows[f"trained vs {other} {m}"] = paired(scores["trained"][m], scores[other][m]) | {
                "ci95": bootstrap_ci(difference)
            }
    return systems, add_holm(rows)


def main_v3() -> None:
    reports = ROOT / "reports"
    result_path = reports / "v3_test_comparison.json"
    if result_path.exists():
        sys.exit("The v3 finalist has already been evaluated on TEST.")
    for name in ("v3_final.json", "v3_test_plan.md"):
        require_committed(reports / name)
    state = git_state()
    if state["code_modified"]:
        sys.exit("Commit the code first, so the results belong to a known version.")
    final = json.loads((reports / "v3_final.json").read_text())
    first_stage = load_run(ROOT / "runs" / f"{final['first_stage']}_test.trec")
    runs = rank_v3(final, first_stage, load_queries("test"), load_corpus())
    for group, group_runs in runs.items():
        for name, run in zip(final[group]["runs"], group_runs, strict=True):
            config = {
                "split": "test",
                "model": name,
                "first_stage": final["first_stage"],
                "depth": final["depth"],
                "weight": final[group]["weight"],
            }
            save_run(f"{name}+denseon@{final['depth']}_test", run, config, None, {})

    # Labels are loaded only after every ranking is final.
    qrels = load_qrels("test")
    if first_stage.keys() != qrels.keys():
        sys.exit("The run and the labels do not have the same queries.")
    systems, comparisons = compare_v3(runs | {"denseon": [first_stage]}, qrels)
    result = {
        "plan": "v3_test_plan.md",
        "queries": len(qrels),
        "systems": systems,
        "comparisons": comparisons,
        "machine": machine(),
    } | state
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    comparison = ROOT / "reports" / "test_comparison.json"
    if comparison.exists():
        sys.exit("Every system has already been evaluated on TEST.")
    state = git_state()
    if state["code_modified"]:
        sys.exit("Commit the code first, so the results belong to a known version.")
    chosen = chosen_systems()
    reports = {
        name: ROOT / "reports" / f"test_{name}.json" for name in (*SYSTEMS, *FUSION, *chosen)
    }
    todo = [name for name in reports if not reports[name].exists()]

    corpus, queries = load_corpus(), load_queries("test")
    finished = {}
    for name in todo:
        if name in RERANKED:
            model, depth = RERANKED[name]
            first_stage, scores = (
                load_run(ROOT / "runs" / f"{BASELINE}_test.trec"),
                load_scores(model),
            )
            run = {q: rerank(first_stage[q], scores[q], depth) for q in queries}
            config = CONFIG["rerankers"][model] | {"depth": depth, "first_stage": BASELINE}
            index_bytes, latency = None, {}
        else:
            system = BUILDERS[name](corpus)
            run, latency = timed_run(system, queries)
            config, index_bytes = system.config, system.index_bytes
        save_run(f"{name}_test", run, config | {"split": "test"}, None, latency)
        finished[name] = (config, index_bytes, run, latency)

    # Labels are loaded only after every ranking is final.
    qrels = load_qrels("test")
    for name, (config, index_bytes, run, latency) in finished.items():
        report = {
            "system": name,
            "config": config,
            **summarize(run, qrels),
            "latency": latency or "see reports/latency.json",
            "index_mb": index_bytes / 1e6 if index_bytes else "same as bge-small",
            "machine": machine(),
            **state,
        }
        if name in PUBLISHED:
            difference = report["metrics"]["ndcg@10"] - PUBLISHED[name]
            report["harness_check"] = {
                "published_ndcg@10": PUBLISHED[name],
                "difference": difference,
                "within_tolerance": abs(difference) <= TOLERANCE,
            }
        reports[name].write_text(json.dumps(report, indent=2) + "\n")
        print(name, report["metrics"], report["ci95"])

    runs = {n: load_run(ROOT / "runs" / f"{n}_test.trec") for n in (BASELINE, *FUSION, *chosen)}
    result = {
        "tests_against": BASELINE,
        "queries": len(qrels),
        "comparisons": compare_with_dense(runs, qrels),
    } | state
    comparison.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    {"--v2": main_v2, "--v3": main_v3}.get("".join(sys.argv[1:]), main)()
