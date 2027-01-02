import pytest

from finrank import student_final as final
from finrank.blend import blend, make_folds
from finrank.evaluate import randomization_test

QUERIES = [f"q{i}" for i in range(40)]


def flat(value: float) -> final.Scores:
    """The same score everywhere, except for a small change on every second question."""
    return {q: value + 0.001 * (i % 2) for i, q in enumerate(QUERIES)}


def finalist(alone20: float, alone50: float, blended20: float, blended50: float) -> dict:
    values = {20: (alone20, blended20), 50: (alone50, blended50)}
    return {(f, d): flat(values[d][f == "blended"]) for d in (20, 50) for f in ("alone", "blended")}


def decide(scores: dict, p95: float | None = None, untrained: float = 0.1) -> tuple:
    other = {key: flat(untrained) for key in scores}
    return final.decide(
        lambda chosen: final.tests(scores, other, flat(0.5), flat(0.6), chosen),
        p95,
        lambda a, b: randomization_test(a, b, resamples=2000),
    )


def test_simplest_system_unless_another_is_significantly_better() -> None:
    chosen, rows = decide(finalist(0.4, 0.3, 0.4, 0.3))
    assert chosen == ("alone", 20) and len(rows) == 8
    assert decide(finalist(0.4, 0.3, 0.55, 0.5))[0] == ("blended", 20)


def test_depth_50_needs_a_gain_and_a_low_latency() -> None:
    scores = finalist(0.4, 0.3, 0.55, 0.57)
    assert decide(scores, 499.0)[0] == ("blended", 50)
    assert decide(scores, 501.0)[0] == ("blended", 20)
    with pytest.raises(ValueError, match="latency"):
        decide(scores)


def test_tests_follow_the_chosen_system() -> None:
    _, rows = decide(finalist(0.4, 0.3, 0.55, 0.57), 300.0)
    assert rows["chosen form: 50 vs 20"]["difference"] == pytest.approx(0.02)
    assert rows["chosen vs v2 quality"]["difference"] == pytest.approx(-0.03)
    assert all(row["p_holm"] >= row["p"] for row in rows.values())


def test_verdicts() -> None:
    chosen, rows = decide(finalist(0.4, 0.3, 0.55, 0.5))
    result = final.verdicts(rows, chosen, -0.02, 300.0)
    assert result["success"] and result["our_training_helped"]
    assert not result["as_good_as_v2_quality"] and not result["stretch_goal"]
    assert final.verdicts(rows, chosen, -0.009, None)["success"] is None
    assert final.verdicts(rows, chosen, -0.009, 500.0)["success"] is False
    chosen, rows = decide(finalist(0.4, 0.3, 0.4, 0.3))  # significantly worse is not better
    assert final.verdicts(rows, chosen, -0.2, None)["success"] is False


def test_blending_uses_weights_from_the_other_folds() -> None:
    documents = [f"d{i}" for i in range(20)]
    dense = {q: {d: float(-i) for i, d in enumerate(documents)} for q in QUERIES}
    student = {q: {d: float(i == 5) for i, d in enumerate(documents)} for q in QUERIES}
    qrels = {q: {"d5": 1} for q in QUERIES}
    folds = make_folds(QUERIES)
    runs, weights, best = final.blended(dense, [student, student], qrels, 20, folds)
    assert len(runs) == 2 and len(weights) == 5 and set(weights) == {best}
    assert runs[0]["q0"] == blend(dense["q0"], student["q0"], 20, best)
    assert final.mean(final.ndcg(runs[0], qrels)) == 1.0
    assert final.average([{"a": 0.0}, {"a": 1.0}]) == {"a": 0.5}
