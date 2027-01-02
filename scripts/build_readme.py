"""Fill the tables in README.md from reports/ and draw reports/quality_vs_latency.png.

Only the parts between '<!-- name:start -->' and '<!-- name:end -->' are replaced.
"""

import json
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from finrank.runs import ROOT

REPORTS = ROOT / "reports"
NAMES = {
    "bm25_default": "BM25, default (k1 = 0.9, b = 0.4)",
    "bm25_tuned": "BM25, tuned (k1 = 0.9, b = 0.7)",
    "bge-small": "**Dense: bge-small** (best under 500 ms)",
    "rrf": "RRF fusion (k = 60)",
    "convex": "Convex fusion (alpha = 0.75)",
    "bge-m3@100": "**Dense + bge-reranker-v2-m3**, depth 100 (best quality)",
}
SHORT = {"bm25_tuned": "BM25", "bge-small": "Dense", "rrf": "RRF", "convex": "Convex"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Family -> (color, systems in order of depth). Label offsets keep the names apart.
FAMILIES = {
    "Retrieval and fusion": ("#257de0", ["bm25_tuned", "bge-small", "rrf", "convex"]),
    "Dense + MiniLM": ("#f47230", ["minilm@20", "minilm@50", "minilm@100"]),
    "Dense + bge-reranker-v2-m3": ("#00b894", ["bge-m3@20", "bge-m3@50", "bge-m3@100"]),
}


def read(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / f"{name}.json").read_text())


def milliseconds(value: float) -> str:
    return f"{value:,.1f} ms" if value < 100 else f"{value / 1000:,.2f} s"


def latency_cell(times: dict[str, float] | None) -> str:
    if times is None:
        return "–"
    if "p95_ms" in times:
        return f"{milliseconds(times['p50_ms'])} / {milliseconds(times['p95_ms'])}"
    return f"{milliseconds(times['p50_ms'])} / max {milliseconds(times['max_ms'])}"


def p_text(p: float) -> str:
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def results_table() -> str:
    tests, latency = read("test_comparison")["comparisons"], read("latency")["latency"]
    lines = [
        "| System | nDCG@10 (95% CI) | Published nDCG@10 | MRR@10 | Recall@100 "
        "| Latency p50 / p95 |",
        "|---|---|---|---|---|---|",
    ]
    for name, label in NAMES.items():
        report = read(f"test_{name}")
        scores, (low, high) = report["metrics"], report["ci95"]["ndcg@10"]

        def cell(metric: str, name: str = name, scores: dict = scores) -> str:
            test = tests.get(f"{name} {metric}")
            star = "" if test is None or not test["significant"] else "\\*"
            return f"{scores[metric]:.3f}{star}"

        published = report.get("harness_check", {}).get("published_ndcg@10")
        lines.append(
            f"| {label} | {cell('ndcg@10')} ({low:.3f}–{high:.3f}) "
            f"| {published or '–'} | {cell('mrr@10')} | {cell('recall@100')} "
            f"| {latency_cell(latency.get(name))} |"
        )
    return "\n".join(lines)


def tests_table() -> str:
    lines = [
        "| Compared with dense alone | Metric | Difference | Wins / losses "
        "| p (Holm) | Significant? |",
        "|---|---|---|---|---|---|",
    ]
    metrics = {"ndcg@10": "nDCG@10", "mrr@10": "MRR@10", "recall@100": "Recall@100"}
    labels = {"rrf": "RRF", "convex": "Convex fusion", "bge-m3@100": "bge-reranker-v2-m3"}
    for key, row in read("test_comparison")["comparisons"].items():
        name, metric = key.split()
        verdict = "no"
        if row["significant"]:
            verdict = "**yes, better**" if row["difference"] > 0 else "**yes, worse**"
        lines.append(
            f"| {labels[name]} | {metrics[metric]} | {row['difference']:+.3f} "
            f"| {row['wins']} / {row['losses']} | {p_text(row['p_value_holm'])} | {verdict} |"
        )
    return "\n".join(lines)


def dev_table() -> str:
    fusion, reranked, latency = read("fusion_dev"), read("rerank_dev"), read("latency")["latency"]
    systems = fusion["systems"] | reranked["systems"]
    lines = ["| System (DEV) | nDCG@10 | MRR@10 | Latency p50 / p95 |", "|---|---|---|---|"]
    for _, names in FAMILIES.values():
        for name in names:
            scores = systems[name]["metrics"]
            lines.append(
                f"| {SHORT.get(name, name)} | {scores['ndcg@10']:.3f} | {scores['mrr@10']:.3f} "
                f"| {latency_cell(latency[name])} |"
            )
    return "\n".join(lines)


def v2_table() -> str:
    embedders, fusion, rerankers = read("v2_embedders"), read("v2_fusion"), read("v2_rerankers")
    latency = read("v2_embedder_latency")["latency"]
    lines = [
        "| System (DEV, 500 queries) | nDCG@10 (95% CI) | Recall@100 | Latency p50 / p95 "
        "| Test on nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    names = {
        "bge-small": "bge-small (v1)",
        "gte-modernbert": "gte-modernbert-base",
        "qwen3-0.6b": "Qwen3-Embedding-0.6B",
        "denseon": "**DenseOn**",
    }
    rows = [(label, embedders["systems"][name]["dev"], name) for name, label in names.items()]
    rows.append(("DenseOn + BM25", fusion["systems"]["denseon-bm25"], "denseon-bm25"))
    reranked = {
        "qwen@20": "Qwen3-Reranker-4B alone, top 20",
        "qwen+denseon@20": "**DenseOn + Qwen3-Reranker-4B**, top 20 (chosen)",
        "qwen+denseon@50": "DenseOn + Qwen3-Reranker-4B, top 50",
        "qwen+mxbai+bge+denseon@20": "DenseOn + all three rerankers, top 20",
    }
    rows += [(label, rerankers["systems"][name], name) for name, label in reranked.items()]
    for label, scores, name in rows:
        metrics, (low, high) = scores["metrics"], scores["ci95"]["ndcg@10"]
        test = "–"
        if name in embedders["p_value_holm"]:
            test = f"p = {p_text(embedders['p_value_holm'][name])} against bge-small"
        elif name == "denseon-bm25":
            test = f"p = {p_text(fusion['p_value']['denseon']['ndcg@10'])} against DenseOn"
        elif name in reranked:
            test = f"p = {p_text(rerankers['p_value_holm'][name])} against DenseOn"
        lines.append(
            f"| {label} | {metrics['ndcg@10']:.3f} ({low:.3f}–{high:.3f}) "
            f"| {metrics['recall@100']:.3f} | {latency_cell(latency.get(name))} | {test} |"
        )
    return "\n".join(lines)


def v2_results_table() -> str:
    latency = {
        "bge-small": read("latency")["latency"]["bge-small"],
        "bge-m3@100": read("latency")["latency"]["bge-m3@100"],
        "denseon": read("v2_embedder_latency")["latency"]["denseon"],
    }
    names = {
        "bge-small": "v1 fast: bge-small",
        "bge-m3@100": "v1 quality: bge-small + bge-reranker-v2-m3, top 100",
        "denseon": "**v2 fast: DenseOn**",
        "qwen+denseon@20": "**v2 quality: DenseOn + Qwen3-Reranker-4B**, top 20",
    }
    lines = [
        "| System (TEST, 648 queries) | nDCG@10 (95% CI) | MRR@10 | Recall@100 "
        "| Latency p50 / p95 |",
        "|---|---|---|---|---|",
    ]
    for name, label in names.items():
        report = read(f"test_{name}")
        scores, (low, high) = report["metrics"], report["ci95"]["ndcg@10"]
        lines.append(
            f"| {label} | {scores['ndcg@10']:.3f} ({low:.3f}–{high:.3f}) | {scores['mrr@10']:.3f} "
            f"| {scores['recall@100']:.3f} | {latency_cell(latency.get(name))} |"
        )
    return "\n".join(lines)


def v2_tests_table() -> str:
    labels = {
        "qwen+denseon@20 vs denseon": "v2 quality against v2 fast",
        "denseon vs bge-small": "v2 fast against v1 fast",
        "qwen+denseon@20 vs bge-m3@100": "v2 quality against v1 quality",
    }
    metrics = {"ndcg@10": "nDCG@10", "mrr@10": "MRR@10", "recall@100": "Recall@100"}
    lines = [
        "| Comparison | Metric | Difference | Wins / losses | p (Holm) |",
        "|---|---|---|---|---|",
    ]
    for key, row in read("v2_test_comparison")["comparisons"].items():
        pair, metric = key.rsplit(" ", 1)
        lines.append(
            f"| {labels[pair]} | {metrics[metric]} | {row['difference']:+.3f} "
            f"| {row['wins']} / {row['losses']} | {p_text(row['p_value_holm'])} |"
        )
    return "\n".join(lines)


def v3_table() -> str:
    dev, latency = read("v3_dev")["systems"], read("v3_latency")["latency"]
    test = read("v3_test_comparison")["systems"]
    quality = read("test_qwen+denseon@20")
    # Label, name in the DEV report, TEST scores, latency. Only these two systems were timed for v3.
    rows = [
        ("**DenseOn alone** (live system)", "DenseOn", test["denseon"], latency["DenseOn"]),
        (
            "DenseOn + ettin-17m, not trained by us",
            "ettin-17m untrained, blended@50",
            test["untrained"],
            None,
        ),
        (
            "DenseOn + ettin-17m, trained by us",
            "ettin-17m trained, blended@50",
            test["trained"],
            latency["ettin-17m@50"],
        ),
        ("v2 quality, for comparison", "v2 quality", quality, None),
    ]
    lines = [
        "| System | nDCG@10 on DEV (95% CI) | nDCG@10 on TEST (95% CI) | Latency p50 / p95 |",
        "|---|---|---|---|",
    ]
    for label, name, scores, times in rows:
        cells = []
        for value, (low, high) in (
            (dev[name]["ndcg@10"], dev[name]["ci95"]),
            (scores["metrics"]["ndcg@10"], scores["ci95"]["ndcg@10"]),
        ):
            cells.append(f"{value:.3f} ({low:.3f}–{high:.3f})")
        lines.append(f"| {label} | {' | '.join(cells)} | {latency_cell(times)} |")
    return "\n".join(lines)


def v3_tests_table() -> str:
    dev, test = read("v3_dev")["tests"], read("v3_test_comparison")["comparisons"]
    lines = [
        "| Trained reranker, blended, against | DEV: difference, p (Holm) "
        "| TEST: difference, p (Holm) |",
        "|---|---|---|",
    ]
    for label, on_dev, on_test in (
        ("DenseOn alone", "blended@50 vs DenseOn", "trained vs denseon ndcg@10"),
        ("the same without our training", "chosen vs untrained", "trained vs untrained ndcg@10"),
    ):
        a, b = dev[on_dev], test[on_test]
        lines.append(
            f"| {label} | {a['difference']:+.3f}, p = {p_text(a['p_holm'])} "
            f"| {b['difference']:+.3f}, p = {p_text(b['p_value_holm'])} |"
        )
    return "\n".join(lines)


def api_load_table() -> str:
    lines = [
        "| Mode | Users | p50 | p95 | Requests per second | Requests measured |",
        "|---|---|---|---|---|---|",
    ]
    for mode, rows in read("api_load")["results"].items():
        for row in rows:
            lines.append(
                f"| {mode} | {row['users']} | {milliseconds(row['p50_ms'])} "
                f"| {milliseconds(row['p95_ms'])} | {row['requests_per_second']:.1f} "
                f"| {row['requests']} |"
            )
    return "\n".join(lines)


def draw_plot() -> None:
    systems = read("fusion_dev")["systems"] | read("rerank_dev")["systems"]
    latency = read("latency")["latency"]
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    figure, axes = plt.subplots(figsize=(9, 5.2), dpi=160)
    axes.axvline(500, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    axes.text(530, 0.262, "500 ms limit", color=MUTED, fontsize=10, va="bottom")
    offsets = {
        "rrf": (9, -4),
        "bge-small": (-9, -4),
        "convex": (9, -1),
        "minilm@50": (2, 9),
        "minilm@100": (9, -4),
    }
    for family, (color, names) in FAMILIES.items():
        x = [latency[name]["p50_ms"] for name in names]
        y = [systems[name]["metrics"]["ndcg@10"] for name in names]
        is_reranker = "@" in names[0]
        axes.plot(
            x,
            y,
            color=color,
            linewidth=2 if is_reranker else 0,
            marker="o",
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=2,
            label=family,
            zorder=3,
        )
        for name, px, py in zip(names, x, y, strict=True):
            text = f"top {name.split('@')[1]}" if is_reranker else SHORT[name]
            offset = offsets.get(name, (0, 10) if is_reranker else (9, -4))
            align = "center" if offset[0] == 0 else ("right" if offset[0] < 0 else "left")
            axes.annotate(
                text,
                (px, py),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                color=INK,
                fontsize=10,
            )
    axes.set_xscale("log")
    axes.set_xlim(2, 50_000)
    axes.set_ylim(0.25, 0.48)
    ticks = {3: "3 ms", 10: "10 ms", 100: "100 ms", 1000: "1 s", 10_000: "10 s"}
    axes.set_xticks(list(ticks), list(ticks.values()))
    axes.minorticks_off()
    axes.set_xlabel("Median latency per query on an Apple M2 CPU (log scale)", color=MUTED)
    axes.set_ylabel("nDCG@10 on DEV", color=MUTED)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.legend(
        loc="lower right",
        facecolor="white",
        edgecolor="white",
        framealpha=1,
        labelcolor=INK,
        bbox_to_anchor=(1, 0.06),
    )
    axes.set_title(
        "The large reranker gives the best ranking but takes seconds per query",
        loc="left",
        color=INK,
        fontsize=13,
        pad=14,
    )
    figure.tight_layout()
    figure.savefig(REPORTS / "quality_vs_latency.png")


def fill(text: str, name: str, content: str) -> str:
    pattern = rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)"
    text, count = re.subn(pattern, lambda m: f"{m[1]}{content}\n{m[2]}", text, flags=re.DOTALL)
    if count != 1:
        raise ValueError(f"expected exactly one {name} section, found {count}")
    return text


def main() -> None:
    draw_plot()
    path = ROOT / "README.md"
    text = path.read_text()
    tables = {
        "results": results_table,
        "tests": tests_table,
        "dev": dev_table,
        "v2-results": v2_results_table,
        "v2-tests": v2_tests_table,
        "v2": v2_table,
        "v3": v3_table,
        "v3-tests": v3_tests_table,
        "api-load": api_load_table,
    }
    for name, table in tables.items():
        text = fill(text, name, table())
    path.write_text(text)


if __name__ == "__main__":
    main()
