import sys

import numpy as np
import pytest

from finrank import bm25, fusion
from finrank.fusion import Candidates
from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from compare_fusion import choose_first_stage  # noqa: E402

#            bm25 rank   dense rank
#   a            1           3
#   b            2           1
#   c            3           2
TOY = Candidates(["a", "b", "c"], np.array([9.0, 5.0, 1.0]), np.array([0.1, 0.8, 0.6]))


def test_rrf_matches_the_example_computed_by_hand() -> None:
    fused = fusion.rrf(TOY, k=60)
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 63)  # 0.032266
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)  # 0.032522
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)  # 0.032002
    assert fused["a"] == pytest.approx(0.032266, abs=1e-6)
    assert list(fusion.top(fused, 2)) == ["b", "a"]


def test_equal_scores_share_a_rank() -> None:
    assert fusion.ranks(np.array([0.0, 7.0, 0.0, 3.0])).tolist() == [3, 1, 3, 2]


def test_convex_matches_the_example_computed_by_hand() -> None:
    # z(bm25) = (4, 0, -4) / sqrt(32 / 3); z(dense) = (-0.4, 0.3, 0.1) / sqrt(0.26 / 3)
    fused = fusion.convex(TOY, alpha=0.25)
    expected = 0.25 * -0.4 / np.sqrt(0.26 / 3) + 0.75 * 4 / np.sqrt(32 / 3)
    assert fused["a"] == pytest.approx(expected)


def test_alpha_ends_give_the_single_systems() -> None:
    assert list(fusion.top(fusion.convex(TOY, 0.0), 3)) == ["a", "b", "c"]
    assert list(fusion.top(fusion.convex(TOY, 1.0), 3)) == ["b", "c", "a"]


def test_zscore_of_equal_scores_is_zero() -> None:
    assert fusion.zscore(np.full(3, 0.1, dtype=np.float32)).tolist() == [0, 0, 0]


def test_merge_gives_both_real_scores_to_every_document() -> None:
    position = {"a": 0, "b": 1, "c": 2, "d": 3}
    merged = fusion.merge(
        {"a": 9.0}, {"b": 0.8}, np.array([9.0, 5.0, 1.0, 0]), np.array([0.1, 0.8, 0.6, 0]), position
    )
    assert merged.doc_ids == ["a", "b"]
    assert merged.bm25.tolist() == [9.0, 5.0]
    assert merged.dense.tolist() == [0.1, 0.8]


def test_score_all_agrees_with_search() -> None:
    docs = {"tax": "How dividends are taxed", "loan": "A mortgage is a loan", "x": "dividend"}
    index = bm25.build_index(bm25.tokenize(list(docs.values())), 0.9, 0.7)
    query = "dividend tax unknownword dividend"
    scores = dict(zip(docs, bm25.score_all(index, query, len(docs)).tolist(), strict=True))
    found = bm25.search(index, list(docs), {"q": query})["q"]
    assert found == pytest.approx({d: s for d, s in scores.items() if s > 0})
    assert bm25.score_all(index, "the", len(docs)).tolist() == [0, 0, 0]


def test_first_stage_needs_a_significant_gain_in_recall() -> None:
    recall = {"bge-small": 0.7, "rrf": 0.75, "convex": 0.74}
    assert choose_first_stage(recall, {"rrf recall@100": 0.01}) == "rrf"
    assert choose_first_stage(recall, {"rrf recall@100": 0.2}) == "bge-small"
    assert choose_first_stage(recall | {"bge-small": 0.8}, {}) == "bge-small"
