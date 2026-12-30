import numpy as np
import pytest

from finrank.blend import blend, make_folds
from finrank.ensemble import Mixer, overlap, weight_grid
from finrank.evaluate import ndcg_at_10, rank_documents

RNG = np.random.default_rng(0)
QUERIES = [f"q{i}" for i in range(20)]
DOCS = [f"d{i:02}" for i in range(30)]


def random_run() -> dict[str, dict[str, float]]:
    # Rounded, so that there are ties to break.
    return {q: dict(zip(DOCS, RNG.normal(size=30).round(1).tolist(), strict=True)) for q in QUERIES}


DENSE, FIRST, SECOND = random_run(), random_run(), random_run()
QRELS = {q: {d: 1 for d in RNG.choice(DOCS, size=3, replace=False)} for q in QUERIES}
SYSTEMS = {"first": FIRST, "second": SECOND, "dense": DENSE}


def test_grid_sums_to_1() -> None:
    assert (
        weight_grid(2)[0] == (0, 1) and weight_grid(2)[-1] == (1, 0) and len(weight_grid(2)) == 21
    )
    grid = weight_grid(4)
    assert len(set(grid)) == len(grid) == 1771
    assert all(sum(row) == pytest.approx(1) and min(row) >= 0 for row in grid)


@pytest.mark.parametrize("weight", [0.0, 0.35, 1.0])
def test_one_reranker_gives_the_same_as_blend(weight: float) -> None:
    mixer = Mixer(DENSE, SYSTEMS, QRELS, 12)
    fast = mixer.ndcg(mixer.mix(["first", "dense"], (weight, 1 - weight)))
    for q in QUERIES:
        slow = rank_documents(blend(DENSE[q], FIRST[q], 12, weight))
        assert fast[q] == pytest.approx(ndcg_at_10(slow, QRELS[q]))


def test_held_out_run_ranks_only_the_head() -> None:
    mixer = Mixer(DENSE, SYSTEMS, QRELS, 12)
    run, fold_weights, _ = mixer.cross_validate(["first", "second", "dense"], make_folds(QUERIES))
    assert len(fold_weights) == 5
    for q in QUERIES:
        before, after = rank_documents(DENSE[q]), rank_documents(run[q])
        assert set(after[:12]) == set(before[:12]) and after[12:] == before[12:]


def test_labels_of_a_fold_do_not_change_its_own_weights() -> None:
    folds = make_folds(QUERIES)
    changed = {q: ({DOCS[0]: 1} if q in folds[0] else labels) for q, labels in QRELS.items()}
    weights = [
        Mixer(DENSE, SYSTEMS, qrels, 12).cross_validate(["first", "second", "dense"], folds)[1]
        for qrels in (QRELS, changed)
    ]
    assert weights[0][0] == weights[1][0]


def test_overlap() -> None:
    result = overlap({"a", "b", "c"}, {"b", "c", "d"})
    assert result == {"first_fails": 3, "second_fails": 3, "both_fail": 2, "jaccard": 0.5}
    assert overlap(set(), set())["jaccard"] == 0
