import numpy as np
import pytest
import ranx

from finrank.evaluate import (
    bootstrap_ci,
    holm,
    kept_share,
    mean_scores,
    per_query_scores,
    randomization_test,
)


def toy_data(max_label: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(0)
    run, qrels = {}, {}
    for q in range(40):
        docs = rng.choice(500, size=150, replace=False)
        run[f"q{q}"] = {f"d{d}": float(s) for d, s in zip(docs, rng.random(150), strict=True)}
        relevant = rng.choice(500, size=rng.integers(1, 15), replace=False)
        qrels[f"q{q}"] = {f"d{d}": int(rng.integers(1, max_label + 1)) for d in relevant}
    return run, qrels


@pytest.mark.parametrize("max_label", [1, 3])
def test_metrics_match_ranx(max_label: int) -> None:
    run, qrels = toy_data(max_label)
    ours = per_query_scores(run, qrels)
    reference = ranx.Run(run)
    ranx.evaluate(ranx.Qrels(qrels), reference, list(ours))
    for name, scores in ours.items():
        assert any(scores.values())
        for query_id, score in scores.items():
            assert score == pytest.approx(reference.scores[name][query_id], abs=1e-6)


def test_metrics_by_hand() -> None:
    run = {"q": {"a": 3.0, "b": 2.0, "c": 1.0}}
    scores = mean_scores(per_query_scores(run, {"q": {"b": 1, "x": 1}}))
    assert scores["mrr@10"] == 0.5
    assert scores["recall@100"] == 0.5
    assert scores["ndcg@10"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


def test_query_missing_from_run_scores_zero() -> None:
    assert per_query_scores({}, {"q": {"a": 1}})["ndcg@10"] == {"q": 0.0}


def test_bootstrap_is_reproducible_and_contains_mean() -> None:
    values = np.random.default_rng(1).random(100)
    scores = {str(i): float(v) for i, v in enumerate(values)}
    low, high = bootstrap_ci(scores)
    assert low < values.mean() < high
    assert (low, high) == bootstrap_ci(scores)
    # For a mean, the interval should be close to mean +- 1.96 standard errors.
    assert high - low == pytest.approx(2 * 1.96 * values.std() / 10, rel=0.05)


def test_randomization_test() -> None:
    a = {str(i): 0.5 for i in range(30)}
    assert randomization_test(a, a) == 1.0
    better = {query_id: score + 0.1 for query_id, score in a.items()}
    assert randomization_test(better, a) < 0.001
    # Three equal differences: only +++ and --- are as extreme, so p is 2/8.
    small = {str(i): 1.0 for i in range(3)}
    zero = dict.fromkeys(small, 0.0)
    assert randomization_test(small, zero) == pytest.approx(0.25, abs=0.02)
    with pytest.raises(ValueError, match="same queries"):
        randomization_test(a, {"0": 0.5})


def test_holm_by_hand() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_p_values_are_plain_numbers_that_can_be_saved() -> None:
    a = {str(i): 1.0 for i in range(20)}
    b = {str(i): 0.0 for i in range(20)}
    assert type(randomization_test(a, b, resamples=100)) is float


def test_kept_share() -> None:
    baseline = {str(i): 0.5 for i in range(50)}
    teacher = {q: 0.6 + int(q) / 1000 for q in baseline}
    half = {q: (teacher[q] + 0.5) / 2 for q in baseline}
    result = kept_share(half, teacher, baseline, resamples=200)
    assert result["share"] == pytest.approx(0.5)
    assert result["low"] == pytest.approx(0.5) and result["high"] == pytest.approx(0.5)
    assert result["resamples_without_teacher_gain"] == 0
    assert kept_share(baseline, teacher, baseline, resamples=10)["share"] == 0
    noisy = {q: 0.5 + (0.3 if int(q) % 3 else -0.4) for q in baseline}
    result = kept_share(noisy, teacher, baseline, resamples=500)
    assert result["low"] < result["share"] < result["high"]
    with pytest.raises(ValueError):
        kept_share({"1": 0.5}, teacher, baseline)
