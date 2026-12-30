"""Find out where dense and bge-m3@100 lose nDCG@10 on DEV.

Writes reports/v2_diagnosis.json and four plots (reports/v2_*.png).
scripts/write_diagnosis.py turns them into reports/v2_diagnosis.md.
"""

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finrank import dense
from finrank.bm25 import word_sets
from finrank.data import load_corpus, load_qrels, load_queries
from finrank.diagnosis import (
    LOSSES,
    count_moves,
    group,
    rank_changes,
    recall_curve,
    split_loss,
    word_overlap,
)
from finrank.evaluate import Qrels, bootstrap_ci, per_query_scores, rank_documents
from finrank.runs import ROOT, git_state, load_run
from finrank.selection import BASELINE
from finrank.systems import load_vectors

REPORTS = ROOT / "reports"
RERANKED = "bge-m3@100"
CUTOFFS = [10, 20, 50, 100, 200, 300, 500, 700, 1000]
# Chosen from the spread of the values, before looking at any score per group.
LENGTH_LIMITS, LENGTH_NAMES = [8, 10, 14], ["up to 8", "9 to 10", "11 to 14", "15 or more"]
OVERLAP_LIMITS = [0.4, 0.6, 0.75]
OVERLAP_NAMES = ["up to 40%", "40 to 60%", "60 to 75%", "over 75%"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FAST = "denseon"
COLORS = {BASELINE: "#257de0", RERANKED: "#f47230", FAST: "#f47230"}
LABELS = {BASELINE: "Dense (bge-small)", RERANKED: "bge-m3@100", FAST: "DenseOn"}


def deep_rankings(queries: dict[str, str]) -> dict[str, list[str]]:
    """Dense search again, down to rank 1000. The saved runs stop at 100."""
    corpus = load_corpus()
    query_vectors = dense.encode_queries(dense.load_model(), list(queries.values()))
    run = dense.search(list(queries), query_vectors, list(corpus), load_vectors(corpus), k=1000)
    return {q: rank_documents(scores) for q, scores in run.items()}


def mean_loss(rankings: dict[str, list[str]], qrels: Qrels) -> dict[str, float]:
    rows = [split_loss(rankings[q], qrels[q]) for q in qrels]
    return {part: float(np.mean([row[part] for row in rows])) for part in LOSSES}


def by_group(
    values: dict[str, float],
    limits: list[float],
    names: list[str],
    ndcg: dict[str, dict[str, float]],
) -> list[dict]:
    rows = []
    for i, query_ids in group(values, limits).items():
        row: dict = {"group": names[i], "queries": len(query_ids)}
        for system, scores in ndcg.items():
            chosen = {q: scores[q] for q in query_ids}
            row[system] = {
                "ndcg@10": float(np.mean(list(chosen.values()))),
                "ci95": bootstrap_ci(chosen),
            }
        rows.append(row)
    return rows


def all_groups(
    qrels: Qrels, queries: dict[str, str], corpus: dict[str, str], ndcg: dict[str, dict[str, float]]
) -> tuple[list[dict], list[dict]]:
    """Mean nDCG@10 by question length and by word overlap with the labelled answer."""
    ids = list(qrels)
    query_words = dict(zip(ids, word_sets([queries[q] for q in ids]), strict=True))
    answers = sorted({d for labels in qrels.values() for d in labels if d in corpus})
    answer_words = dict(zip(answers, word_sets([corpus[d] for d in answers]), strict=True))
    overlap = {
        q: word_overlap(query_words[q], [answer_words[d] for d in qrels[q] if d in answer_words])
        for q in ids
    }
    length = {q: float(len(queries[q].split())) for q in ids}
    by_length = by_group(length, LENGTH_LIMITS, LENGTH_NAMES, ndcg)
    by_overlap = by_group(overlap, OVERLAP_LIMITS, OVERLAP_NAMES, ndcg)
    return by_length, by_overlap


def style(axes: plt.Axes, title: str) -> None:
    axes.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)


def save(figure: plt.Figure, name: str, prefix: str = "v2") -> None:
    figure.tight_layout()
    figure.savefig(REPORTS / f"{prefix}_{name}.png")
    plt.close(figure)


def plot_loss(loss: dict[str, dict[str, float]], other: str = RERANKED, prefix: str = "v2") -> None:
    figure, axes = plt.subplots(figsize=(9, 2.9), dpi=160)
    shades = ["#184f95", "#5598e7", "#b7d3f6"]
    for y, system in enumerate((other, BASELINE)):
        left = 0.0
        for part, color in zip(LOSSES, shades, strict=True):
            value = loss[system][part]
            axes.barh(y, value, left=left, height=0.5, color=color, edgecolor="white", linewidth=2)
            axes.text(
                left + value / 2,
                y,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=INK if color == shades[2] else "white",
                fontsize=10,
            )
            left += value
    axes.set_yticks([0, 1], [LABELS[other], LABELS[BASELINE]])
    axes.set_xlabel("Lost nDCG@10 on DEV (1 minus the score)", color=MUTED)
    style(axes, "Where the ranking loses nDCG@10")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in shades]
    axes.legend(
        handles,
        [part[0].upper() + part[1:] for part in LOSSES],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.28),
        frameon=False,
        labelcolor=INK,
    )
    save(figure, "loss", prefix)


def plot_recall(
    recall: dict[str, dict[int, float]], labelled: tuple[str, ...] = (BASELINE,), prefix: str = "v2"
) -> None:
    figure, axes = plt.subplots(figsize=(8, 4.6), dpi=160)
    for system, curve in recall.items():
        axes.plot(
            list(curve),
            list(curve.values()),
            color=COLORS[system],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=LABELS[system] + (" (reorders the top 100)" if system == RERANKED else ""),
        )
    for system, k in itertools.product(labelled, (10, 100, 1000)):
        value = recall[system][k]
        axes.annotate(
            f"{value:.3f}",
            (k, value),
            xytext=(0, -17 if system == BASELINE else 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=10,
        )
    axes.set_xscale("log")
    axes.set_xticks(
        [10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1000"]
    )
    axes.minorticks_off()
    axes.set_ylim(0.4, 1)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_xlabel("k, number of documents (log scale)", color=MUTED)
    axes.set_ylabel("Recall@k on DEV", color=MUTED)
    style(axes, "Share of labelled answers found in the first k documents")
    axes.legend(loc="upper left", frameon=False, labelcolor=INK)
    save(figure, "recall", prefix)


def plot_groups(
    length: list[dict], overlap: list[dict], other: str = RERANKED, prefix: str = "v2"
) -> None:
    figure, both = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160, sharey=True)
    titles = ("By question length (words)", "By words shared with the labelled answer")
    for axes, rows, title in zip(both, (length, overlap), titles, strict=True):
        for shift, system in ((-0.19, BASELINE), (0.19, other)):
            x = np.arange(len(rows)) + shift
            means = np.array([row[system]["ndcg@10"] for row in rows])
            low, high = np.array([row[system]["ci95"] for row in rows]).T
            axes.bar(x, means, width=0.35, color=COLORS[system], label=LABELS[system])
            axes.errorbar(
                x,
                means,
                yerr=[means - low, high - means],
                fmt="none",
                ecolor=INK,
                elinewidth=1,
                capsize=3,
            )
        axes.set_xticks(
            range(len(rows)), [f"{row['group']}\n{row['queries']} queries" for row in rows]
        )
        axes.grid(axis="y", color=GRID, linewidth=1)
        style(axes, title)
    both[0].set_ylabel("nDCG@10 on DEV, with 95% interval", color=MUTED)
    both[0].legend(loc="upper left", frameon=False, labelcolor=INK)
    both[0].set_ylim(0, 0.8)
    save(figure, "groups", prefix)


def plot_ranks(pairs: list[tuple[int, int]]) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 6), dpi=160)
    old, new = np.array(pairs).T
    axes.plot([1, 100], [1, 100], color=MUTED, linewidth=1, dashes=(4, 3))
    axes.axhline(10.5, color=GRID, linewidth=1.5, zorder=0)
    axes.axvline(10.5, color=GRID, linewidth=1.5, zorder=0)
    axes.scatter(old, new, s=22, color=COLORS[BASELINE], alpha=0.4, linewidths=0)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xticks(ticks, [str(tick) for tick in ticks])
    axes.set_yticks(ticks, [str(tick) for tick in ticks])
    axes.minorticks_off()
    axes.invert_yaxis()
    axes.set_xlabel("Rank in dense search (log scale, 1 = best)", color=MUTED)
    axes.set_ylabel("Rank after bge-m3@100 (log scale, 1 = best at the top)", color=MUTED)
    axes.text(98, 1.41, "reranker moved it up", ha="right", va="center", color=MUTED, fontsize=10)
    axes.text(1.05, 90, "reranker moved it down", ha="left", color=MUTED, fontsize=10)
    style(axes, "Each dot is a labelled answer in dense's top 100")
    save(figure, "ranks")


def main() -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    qrels, queries, corpus = load_qrels("dev"), load_queries("dev"), load_corpus()
    runs = {name: load_run(ROOT / "runs" / f"{name}_dev.trec") for name in (BASELINE, RERANKED)}
    rankings = {name: {q: rank_documents(run[q]) for q in qrels} for name, run in runs.items()}
    ndcg = {name: per_query_scores(run, qrels)["ndcg@10"] for name, run in runs.items()}

    loss = {name: mean_loss(ranking, qrels) for name, ranking in rankings.items()}

    deep = deep_rankings({q: queries[q] for q in qrels})
    if any(set(deep[q][:100]) != set(rankings[BASELINE][q]) for q in qrels):
        raise SystemExit("The new dense search does not reproduce runs/bge-small_dev.trec")
    recall = {
        BASELINE: recall_curve(deep, qrels, CUTOFFS),
        RERANKED: recall_curve(rankings[RERANKED], qrels, [k for k in CUTOFFS if k <= 100]),
    }

    by_length, by_overlap = all_groups(qrels, queries, corpus, ndcg)
    pairs = rank_changes(rankings[BASELINE], rankings[RERANKED], qrels)
    report = {
        "split": "dev",
        "queries": len(qrels),
        "labelled_answers": sum(len(labels) for labels in qrels.values()),
        "ndcg@10": {name: float(np.mean(list(scores.values()))) for name, scores in ndcg.items()},
        "loss": loss,
        "recall": recall,
        "by_length": by_length,
        "by_overlap": by_overlap,
        "labelled_in_top_100": len(pairs),
        "rank_moves": count_moves(pairs),
    } | git_state()
    (REPORTS / "v2_diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_loss(loss)
    plot_recall(recall)
    plot_groups(by_length, by_overlap)
    plot_ranks(pairs)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
