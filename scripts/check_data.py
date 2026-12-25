"""Check FiQA counts and split separation; write reports/data_counts.json."""

import json
import logging

from finrank.data import SPLITS, assert_disjoint, count_qrels, load_corpus, load_queries
from finrank.runs import ROOT

EXPECTED = {"documents": 57_600, "test_queries": 648, "test_qrels": 1_706}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    corpus = load_corpus()
    query_ids = {split: set(load_queries(split)) for split in SPLITS}
    assert_disjoint(query_ids)
    counts = {"documents": len(corpus)}
    for split in SPLITS:
        total, to_dropped = count_qrels(split, corpus)
        counts |= {
            f"{split}_queries": len(query_ids[split]),
            f"{split}_qrels": total,
            f"{split}_qrels_to_empty_documents": to_dropped,
        }
    print(json.dumps(counts, indent=2))
    wrong = {key: counts[key] for key, value in EXPECTED.items() if counts[key] != value}
    if wrong:
        raise SystemExit(f"Unexpected counts: {wrong}, expected {EXPECTED}")
    (ROOT / "reports" / "data_counts.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
