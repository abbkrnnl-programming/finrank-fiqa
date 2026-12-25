import pytest

from finrank import systems

CORPUS = {"tax": "How dividends are taxed", "loan": "A mortgage is a loan for a house"}


def test_default_bm25_is_the_agreed_setting() -> None:
    config = systems.BUILDERS["bm25_default"](CORPUS).config
    assert (config["k1"], config["b"]) == (0.9, 0.4)


def test_timed_run_keeps_every_query_and_warms_up_first() -> None:
    calls = []

    def search(text: str) -> dict[str, float]:
        calls.append(text)
        return {"tax": 1.0}

    run, latency = systems.timed_run(systems.System({}, 0, search), {"q1": "a", "q2": "b"})
    assert calls == ["a", "b", "a", "b"]
    assert run == {"q1": {"tax": 1.0}, "q2": {"tax": 1.0}}
    assert 0 <= latency["p50_ms"] <= latency["p95_ms"]


def test_bm25_system_searches_and_reports_size() -> None:
    system = systems.bm25_system(CORPUS, k1=0.9, b=0.4)
    run, _ = systems.timed_run(system, {"q1": "dividend tax", "q2": "zebra"})
    assert list(run["q1"]) == ["tax"]
    assert run["q2"] == {}
    assert system.index_bytes > 0


def test_summarize() -> None:
    summary = systems.summarize({"q": {"a": 1.0}}, {"q": {"a": 1}})
    assert summary["metrics"]["ndcg@10"] == pytest.approx(1.0)
    assert summary["queries"] == 1
