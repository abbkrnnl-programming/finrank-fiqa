from finrank import bm25

CORPUS = {
    "tax": "How dividends are taxed",
    "loan": "A mortgage is a loan for a house",
    "fund": "Index funds track the stock market",
}
QUERIES = {"q1": "dividend tax", "q2": "mortgage loans", "q3": "zebra"}


def test_search_finds_matching_documents() -> None:
    index = bm25.build_index(bm25.tokenize(list(CORPUS.values())), k1=1.2, b=0.75)
    run = bm25.search(index, list(CORPUS), QUERIES)
    assert list(run["q1"]) == ["tax"]  # works because of stemming
    assert list(run["q2"]) == ["loan"]
    assert run["q3"] == {}


def test_grid_covers_the_agreed_range() -> None:
    assert (bm25.K1_GRID[0], bm25.K1_GRID[-1]) == (0.6, 1.5)
    assert (bm25.B_GRID[0], bm25.B_GRID[-1]) == (0.2, 0.9)


def test_tune_returns_best_first() -> None:
    qrels = {"q1": {"tax": 1}, "q2": {"loan": 1}}
    results = bm25.tune(CORPUS, QUERIES, qrels, k1_grid=[0.6, 1.5], b_grid=[0.2, 0.9], workers=2)
    scores = [row["ndcg@10"] for row in results]
    assert len({(row["k1"], row["b"]) for row in results}) == 4
    assert scores == sorted(scores, reverse=True)


def test_word_sets_are_stemmed_and_without_stopwords() -> None:
    assert bm25.word_sets(["The dividends of a dividend", "the"]) == [{"dividend"}, set()]
