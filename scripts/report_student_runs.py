"""Held-out TRAIN results and training curves of the v3 students. No DEV.

Writes reports/v3_held_out.json and reports/v3_curves.png.
"""

import json
from typing import Any

import matplotlib
import numpy as np

from finrank import student_data, teacher
from finrank import student_runs as runs
from finrank.data import load_qrels
from finrank.evaluate import bootstrap_ci, ndcg_at_10, rank_documents
from finrank.runs import ROOT, git_state, load_run
from finrank.student_import import ARTIFACT_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORTS = ROOT / "reports"
WINDOW = 50  # steps in one average of the noisy training loss
BLUE, INK, GRID = "#2a78d6", "#3d3d3a", "#e3e2dd"


def per_question(name: str, rows: dict[str, list[str]], labels: dict) -> dict[str, float]:
    scores = np.load(ARTIFACT_DIR / name / "held_out.npy")
    return {
        q: ndcg_at_10(rank_documents(dict(zip(documents, row.tolist(), strict=True))), labels[q])
        for (q, documents), row in zip(rows.items(), scores, strict=True)
    }


def smooth(losses: list[float]) -> list[float]:
    """Means of separate blocks of 50 steps."""
    return [float(np.mean(losses[i : i + WINDOW])) for i in range(0, len(losses), WINDOW)]


def curve(report: dict[str, Any]) -> dict[str, Any]:
    losses = [row["loss"] for row in report["history"] if "loss" in row]
    metrics = [(row["step"], row["metric"]) for row in report["history"] if "metric" in row]
    return {
        "steps": len(losses),
        "planned_steps": report["train_config"]["epochs"] * len(losses_per_epoch(report)),
        "best_step": report["best_step"],
        "patience_reached": report["stopped_early"],
        "held_out_by_step": metrics,
        "drop_after_best": report["best_metric_in_training"] - metrics[-1][1],
        "loss_first_50_steps": float(np.mean(losses[:WINDOW])),
        "loss_last_50_steps": float(np.mean(losses[-WINDOW:])),
        "loss_epoch_1": float(np.mean(losses_per_epoch(report))),
        "loss_epoch_2": float(np.mean(losses_per_epoch(report, 2))),
        "loss_by_50_steps": smooth(losses),
    }


def losses_per_epoch(report: dict[str, Any], epoch: int = 1) -> list[float]:
    return [row["loss"] for row in report["history"] if row.get("epoch") == epoch]


def plot(curves: dict[str, dict[str, Any]], order: list[str]) -> None:
    plt.rcParams |= {"font.size": 9, "text.color": INK, "axes.labelcolor": INK}
    figure, axes = plt.subplots(2, len(order), figsize=(2.4 * len(order), 5), sharex=True)
    for column, name in enumerate(order):
        row, (top, bottom) = curves[name], axes[:, column]
        losses = row["loss_by_50_steps"]
        top.plot([(i + 0.5) * WINDOW for i in range(len(losses))], losses, color=BLUE, lw=2)
        top.set_title(name.replace("_both", "\nlabels + teacher").replace("_", "\n", 1), fontsize=9)
        steps, metrics = zip(*row["held_out_by_step"], strict=True)
        bottom.plot(steps, metrics, color=BLUE, lw=2)
        best = steps.index(row["best_step"])
        bottom.plot(steps[best], metrics[best], "o", color=BLUE, ms=8, mec="white", mew=2)
        text = f"best: step {steps[best]}"
        bottom.annotate(text, (0.97, 0.05), xycoords="axes fraction", ha="right")
        bottom.set_xlabel("step")
        bottom.set_ylim(0.455, 0.515)
        for axis in (top, bottom):
            axis.grid(color=GRID, lw=0.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_axisbelow(True)
        if column:
            bottom.set_yticklabels([])
    axes[0, 0].set_ylabel("training loss\n(own scale for each recipe)")
    axes[1, 0].set_ylabel("held-out nDCG@10")
    figure.tight_layout()
    figure.savefig(REPORTS / "v3_curves.png", dpi=130)


def main() -> None:
    qrels = load_qrels("train")
    dense = load_run(ROOT / "runs" / "denseon_train.trec")
    inputs = student_data.make_inputs()
    rows, labels = inputs["held_out"], {q: qrels[q] for q in inputs["held_out"]}
    summary = json.loads((REPORTS / "v3_runs" / "summary.json").read_text())
    names = list(summary["held_out_ndcg@10"])
    scores = {name: per_question(name, rows, labels) for name in names}
    scores["DenseOn"] = {q: ndcg_at_10(rank_documents(dense[q]), labels[q]) for q in rows}

    def difference(a: str, b: str) -> dict[str, Any]:
        values = {q: scores[a][q] - scores[b][q] for q in rows}
        return {"difference": float(np.mean(list(values.values()))), "ci95": bootstrap_ci(values)}

    control, fast = (runs.run_name(s, None) for s in (runs.CONTROL, runs.FAST))
    recipe = {r: runs.run_name(runs.CONTROL, r) for r in runs.RECIPES}
    seeds = [runs.run_name(runs.FAST, summary["choices"]["recipe"], s) for s in runs.SEEDS]
    unfiltered = next(name for name in names if "no-filter" in name)
    pairs = [(name, control) for name in recipe.values()]
    pairs += [(recipe["both"], recipe["labels"]), (recipe["both"], recipe["teacher"])]
    pairs += [(unfiltered.replace("_no-filter", ""), unfiltered), (seeds[0], fast)]
    pairs += [(name, "DenseOn") for name in (recipe["both"], seeds[0])]
    seed_means = [summary["held_out_ndcg@10"][name] for name in seeds]
    per_seed = np.array([list(scores[name].values()) for name in seeds])
    curves = {
        name: curve(json.loads((REPORTS / "v3_runs" / f"{name}.json").read_text()))
        for name in names
        if "untrained" not in name
    }
    report = {
        "questions": len(rows),
        "form": f"student alone, DenseOn's top {teacher.TOP}",
        "ndcg@10": {
            name: {"mean": float(np.mean(list(s.values()))), "ci95": bootstrap_ci(s)}
            for name, s in scores.items()
        },
        "choices": summary["choices"],
        "differences": {f"{a} - {b}": difference(a, b) for a, b in pairs},
        "seeds": {
            "scores": dict(zip(seeds, seed_means, strict=True)),
            "range": max(seed_means) - min(seed_means),
            "standard_deviation": float(np.std(seed_means, ddof=1)),
            "questions_with_different_scores": float((np.ptp(per_seed, axis=0) > 1e-12).mean()),
        },
        "curves": curves,
    } | git_state()
    (REPORTS / "v3_held_out.json").write_text(json.dumps(report, indent=1) + "\n")
    plot(curves, [*recipe.values(), unfiltered, *seeds])
    for name, row in report["ndcg@10"].items():
        print(name, round(row["mean"], 4), np.round(row["ci95"], 3))
    for name, row in report["differences"].items():
        print(name, round(row["difference"], 4), np.round(row["ci95"], 4))
    print(report["seeds"])
    for name, row in curves.items():
        hidden = ("loss_by_50_steps", "held_out_by_step")
        print(name, {k: v for k, v in row.items() if k not in hidden})


if __name__ == "__main__":
    main()
