import sys

import pytest

from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from per_query import position, quote, summary, worst_queries  # noqa: E402


def test_worst_queries_are_sorted_by_score_then_by_loss() -> None:
    system = {"a": 0.0, "b": 0.0, "c": 0.5, "d": 0.2}
    dense = {"a": 0.0, "b": 1.0, "c": 1.0, "d": 0.0}
    assert worst_queries(system, dense, 3) == ["b", "a", "d"]


def test_quote_is_one_short_line() -> None:
    assert quote("a\n\nb  c") == "> a b c"
    assert quote("x " * 25) == "> " + " ".join(["x"] * 25)
    assert quote("x " * 26) == "> " + " ".join(["x"] * 25) + " [...]"


def test_position() -> None:
    assert position(["a", "b"], "b") == "rank 2"
    assert position(["a"], "z") == "not in the top 100"


def test_summary_counts_verdicts() -> None:
    notes = {q: {"verdict": v} for q, v in {"a": "Unclear", "b": "Real mistake"}.items()}
    assert summary(notes) == "0 missing label, 1 real mistake, 1 unclear"
    with pytest.raises(ValueError):
        summary({"a": {"verdict": "Typo"}})
