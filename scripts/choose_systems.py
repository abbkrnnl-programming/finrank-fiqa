"""Apply reports/selection_rules.md to the DEV results. Writes reports/final_choice.json."""

import json

from finrank.runs import ROOT, git_state
from finrank.selection import BASELINE, choose, is_fast


def main() -> None:
    dev = json.loads((ROOT / "reports" / "rerank_dev.json").read_text())
    latency = json.loads((ROOT / "reports" / "latency.json").read_text())["latency"]
    ndcg = {name: system["metrics"]["ndcg@10"] for name, system in dev["systems"].items()}
    fast = {name for name in ndcg if is_fast(latency[name])}
    choice = {
        "best_quality": choose(ndcg, dev["p_value_holm"], set(ndcg)),
        "best_under_500ms": choose(ndcg, dev["p_value_holm"], fast),
        "under_500ms": sorted(fast),
        "baseline": BASELINE,
    } | git_state()
    (ROOT / "reports" / "final_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
