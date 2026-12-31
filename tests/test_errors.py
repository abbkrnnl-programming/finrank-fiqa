import pytest

from finrank.errors import (
    add_missing_verdicts,
    excerpt,
    explain,
    fixable_queries,
    lowest_fixable,
    most_hurt,
    perfect_reranker,
)

DENSE = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
RERANKER = {"a": -1.0, "b": 0.0, "c": 1.0, "d": 9.0}


def test_most_hurt_uses_the_final_score_and_then_the_id_for_ties() -> None:
    before = {"10": 0.5, "9": 0.5, "3": 1.0, "4": 0.2, "5": 0.9}
    after = {"10": 0.0, "9": 0.0, "3": 0.5, "4": 0.3, "5": 0.1}
    assert most_hurt(before, after, 10) == ["5", "9", "10", "3"]  # "4" got better
    assert most_hurt(before, after, 2) == ["5", "9"]


def test_lowest_fixable_skips_the_first_list_and_hopeless_queries() -> None:
    before = {"1": 0.0, "2": 0.4, "3": 0.0, "4": 0.0, "5": 0.6}
    after = {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.5}
    picked = lowest_fixable(before, after, {"1", "2", "4", "5"}, {"4"}, 10)
    assert picked == ["2", "1", "5"]


def test_only_labelled_documents_in_the_head_make_a_query_fixable() -> None:
    qrels = {"1": {"b": 1}, "2": {"c": 1}, "3": {"a": 0}, "4": {"x": 1}}
    assert fixable_queries(dict.fromkeys(qrels, DENSE), qrels, 2) == {"1"}


def test_perfect_reranker_cannot_reach_below_the_depth() -> None:
    qrels = {"1": {"b": 1}, "2": {"c": 1}, "3": {"b": 1, "x": 1}}
    scores = perfect_reranker(dict.fromkeys(qrels, DENSE), qrels, 2)
    assert scores["1"] == 1 and scores["2"] == 0
    assert scores["3"] == pytest.approx(1 / (1 + 1 / 1.584962500721156))


def test_explain_gives_ranks_and_scores() -> None:
    rows = explain(DENSE, RERANKER, {"c": 1, "x": 1, "d": 0}, depth=3, weight=0.6)
    # Among a, b, c the reranker reverses the order, and "d" stays although its score is highest.
    assert list(rows) == ["c", "b", "a", "d", "x"]
    c = rows["c"]
    assert (c.rank_before, c.rank_after, c.labelled) == (3, 1, True)
    assert c.dense == 0.7 and c.reranker == 1.0
    assert c.final == pytest.approx(0.6 * c.reranker_z + 0.4 * c.dense_z)
    d, x = rows["d"], rows["x"]
    assert (d.rank_before, d.rank_after, d.reranker, d.final, d.labelled) == (
        4,
        4,
        None,
        None,
        False,
    )
    assert x.labelled and x.rank_before is x.rank_after is x.dense is x.final is None


def test_excerpt_is_short_and_safe_in_a_table() -> None:
    assert excerpt("one\ntwo | three four", max_words=3) == "one two \\| [...]"
    assert excerpt("short", max_words=3) == "short"


def test_written_verdicts_are_kept_and_new_ones_are_empty() -> None:
    assert add_missing_verdicts({"1": "mine"}, ["2", "1"]) == {"2": "", "1": "mine"}
    with pytest.raises(ValueError, match="not in the lists"):
        add_missing_verdicts({"7": "mine"}, ["1"])
