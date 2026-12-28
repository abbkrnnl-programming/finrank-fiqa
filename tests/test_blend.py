import pytest

from finrank.blend import best_weight, blend, cross_validate, make_folds
from finrank.evaluate import rank_documents
from finrank.rerank import rerank

DENSE = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.1}
RERANKER = {"a": -5.0, "b": 1.0, "c": 9.0, "d": 99.0}


def test_weight_0_is_dense_and_weight_1_is_the_reranker() -> None:
    assert rank_documents(blend(DENSE, RERANKER, 3, 0)) == rank_documents(DENSE)
    pure = rank_documents(rerank(DENSE, RERANKER, 3))
    assert rank_documents(blend(DENSE, RERANKER, 3, 1)) == pure == ["c", "b", "a", "d"]


def test_blend_by_hand() -> None:
    mixed = blend({"a": 1, "b": 0}, {"a": 0, "b": 10}, 2, 0.75)
    assert mixed == pytest.approx({"a": -0.5, "b": 0.5})  # z-scores are +1 and -1


def test_folds_cover_every_query_once_and_are_fixed() -> None:
    queries = [str(i) for i in range(23)]
    folds = make_folds(queries)
    assert sorted(q for fold in folds for q in fold) == sorted(queries)
    assert {len(fold) for fold in folds} == {4, 5}
    assert folds == make_folds(queries[::-1])


def test_best_weight_prefers_the_smaller_on_a_tie() -> None:
    assert best_weight({0.5: {"q": 1.0}, 0.2: {"q": 1.0}, 0.9: {"q": 0.0}}, ["q"]) == 0.2


def test_a_fold_never_chooses_its_own_weight() -> None:
    """Query a wants weight 1, the others want 0, so a must get 0 when it is held out."""

    def score(query_id: str, weight: float) -> float:
        return 10 * weight if query_id == "a" else 1 - weight

    weight_of, chosen = cross_validate(["a", "b", "c"], [["a"], ["b"], ["c"]], score, [0.0, 1.0])
    assert weight_of["a"] == 0
    assert chosen == [0, 1, 1]
