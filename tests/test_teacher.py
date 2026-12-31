from finrank import teacher

CORPUS = {f"d{i:03}": f"text {i}" for i in range(130)}
RUN = {q: {f"d{i:03}": 1 - i / 200 for i in range(100)} for q in ("1", "2", "3")}
QRELS = {"1": {"d000": 1, "d120": 1}, "2": {"d050": 1, "empty": 1, "d121": 0}, "3": {}}
QUERIES = {"1": "a", "2": "b", "3": "c"}


def test_candidates_hold_the_top_some_deeper_ones_and_all_labelled() -> None:
    chosen = teacher.candidates(RUN, QRELS, CORPUS)
    top = {f"d{i:03}" for i in range(20)}
    for q, documents in chosen.items():
        assert top <= set(documents) and documents == sorted(set(documents))
        deep = [d for d in documents if 20 <= int(d[1:]) < 100]
        assert 5 <= len(deep) <= 6, q  # 6 if a labelled one is not among the random ones
    assert "d120" in chosen["1"] and "d050" in chosen["2"]
    assert not {"empty", "d121"} & set(chosen["2"])  # no text, and not labelled relevant
    assert len(chosen["3"]) == 25
    assert chosen == teacher.candidates(RUN, QRELS, CORPUS)


def test_inputs_hold_no_labels() -> None:
    inputs = teacher.make_inputs(RUN, QRELS, QUERIES, CORPUS)
    assert inputs.keys() == {
        "first_stage",
        "query_ids",
        "doc_ids",
        "queries_sha256",
        "documents_sha256",
    }
    assert inputs["query_ids"] == list(RUN) and len(inputs["doc_ids"]) == 3


def test_held_out_queries_are_fixed_and_unique() -> None:
    queries = {str(i): "" for i in range(2000)}
    first = teacher.held_out_ids(queries)
    assert len(set(first)) == 500 and set(first) <= queries.keys()
    assert first == teacher.held_out_ids(dict(reversed(queries.items())))
