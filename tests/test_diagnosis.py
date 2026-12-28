import pytest

from finrank.diagnosis import (
    LOSSES,
    count_moves,
    excess_lead,
    group,
    rank_changes,
    recall_curve,
    split_loss,
    word_overlap,
)
from finrank.evaluate import ndcg_at_10

FILLER = [f"x{i}" for i in range(200)]


def ranking_with(places: dict[int, str]) -> list[str]:
    """200 documents without a label, with some documents put at the given ranks."""
    ranking = list(FILLER)
    for rank, doc_id in places.items():
        ranking[rank - 1] = doc_id
    return ranking


@pytest.mark.parametrize(("rank", "part"), [(150, 0), (50, 1), (5, 2)])
def test_one_answer_loses_in_exactly_one_part(rank: int, part: int) -> None:
    ranking = ranking_with({rank: "a"})
    loss = split_loss(ranking, {"a": 1})
    expected = 1 - ndcg_at_10(ranking, {"a": 1})
    assert [loss[name] for name in LOSSES] == pytest.approx(
        [expected if i == part else 0 for i in range(3)]
    )


def test_parts_add_up() -> None:
    labels = {"a": 1, "b": 1, "c": 1, "missing": 1}
    ranking = ranking_with({3: "a", 40: "b", 120: "c"})
    loss = split_loss(ranking, labels)
    assert sum(loss.values()) == pytest.approx(1 - ndcg_at_10(ranking, labels))
    assert min(loss.values()) > 0


def test_perfect_ranking_loses_nothing() -> None:
    assert sum(split_loss(["a", "x"], {"a": 1}).values()) == 0


def test_recall_curve() -> None:
    rankings = {"q": ranking_with({2: "a", 30: "b"})}
    assert recall_curve(rankings, {"q": {"a": 1, "b": 1}}, [1, 10, 100]) == {1: 0, 10: 0.5, 100: 1}


def test_word_overlap_uses_the_best_answer() -> None:
    assert word_overlap({"a", "b"}, [{"a"}, {"a", "b", "c"}, set()]) == 1
    assert word_overlap({"a", "b"}, [{"a"}]) == 0.5
    assert word_overlap(set(), [{"a"}]) == 0


def test_group_puts_limits_into_the_lower_bin() -> None:
    assert group({"p": 1, "q": 2, "r": 3}, [1, 2]) == {0: ["p"], 1: ["q"], 2: ["r"]}


def test_rank_changes_and_moves() -> None:
    before = {"q": ranking_with({1: "a", 20: "b"})}
    after = {"q": ranking_with({15: "a", 4: "b"})}
    pairs = rank_changes(before, after, {"q": {"a": 1, "b": 1, "missing": 1}})
    assert pairs == [(1, 15), (20, 4)]
    assert count_moves(pairs) == {
        "up": 1,
        "down": 1,
        "same": 0,
        "into the top 10": 1,
        "out of the top 10": 1,
    }


def test_excess_lead_is_the_difference_of_the_two_leads() -> None:
    queries = [str(i) for i in range(50)]
    baseline = {split: dict.fromkeys(queries, 0.4) for split in ("train", "dev")}
    model = {"train": dict.fromkeys(queries, 0.7), "dev": dict.fromkeys(queries, 0.5)}
    result = excess_lead(model, baseline)
    assert result["lead_train"] == pytest.approx(0.3)
    assert result["lead_dev"] == pytest.approx(0.1)
    assert result["excess"] == pytest.approx(0.2)
    assert result["excess_ci95"] == pytest.approx([0.2, 0.2])
