"""What the training loop must do, on a toy model."""

import copy
from collections.abc import Callable, Iterator

import pytest
import torch

from finrank.train_student import QueryList, TrainConfig, TrainResult, train

CONFIG = TrainConfig(
    learning_rate=0.1, epochs=4, lists_per_step=2, warmup_steps=2, eval_every=2, patience=100
)


def toy_lists(count: int = 8) -> list[QueryList]:
    """A document is relevant if its first number is positive. The second number is noise."""
    generator = torch.Generator().manual_seed(1)
    result = []
    for i in range(count):
        noise = torch.randn(4, generator=generator).tolist()
        labelled = [d == i % 4 for d in range(4)]
        documents = [f"{1 if y else -1} {n}" for y, n in zip(labelled, noise, strict=True)]
        negative = [not y for y in labelled]
        result.append(
            QueryList(str(i), documents, labelled, negative, [float(y) for y in labelled])
        )
    return result


def toy_model() -> torch.nn.Module:
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-0.2, 0.05]]))  # starts with the wrong order
        model.bias.zero_()
    return model


def score(model: torch.nn.Module, item: QueryList) -> torch.Tensor:
    return model(torch.tensor([[float(x) for x in d.split()] for d in item.documents])).squeeze(1)


def loss(scores: torch.Tensor, item: QueryList) -> torch.Tensor:
    return -torch.log_softmax(scores, dim=0)[item.labelled.index(True)]


def accuracy(model: torch.nn.Module) -> float:
    """How often the relevant document is first."""
    hits = [int(score(model, x).argmax()) == x.labelled.index(True) for x in toy_lists()]
    return sum(hits) / len(hits)


def scripted(values: list[float]) -> Callable[[torch.nn.Module], float]:
    """An evaluation with known results, one after another."""
    results: Iterator[float] = iter(values)
    return lambda model: next(results)


def updates(result: TrainResult) -> list[dict[str, float]]:
    return [row for row in result.history if "loss" in row]


def evaluations(result: TrainResult) -> list[dict[str, float]]:
    return [row for row in result.history if "metric" in row]


def test_it_learns() -> None:
    model = toy_model()
    before = accuracy(model)
    result = train(model, toy_lists(), score, loss, accuracy, CONFIG)
    assert before < 0.5
    assert accuracy(model) == result.best_metric == 1.0
    assert updates(result)[-1]["loss"] < updates(result)[0]["loss"]


def test_same_seed_same_weights_and_another_seed_another_order() -> None:
    weights = []
    for seed in (0, 0, 1):
        model = toy_model()
        settings = TrainConfig(**{**vars(CONFIG), "seed": seed, "lists_per_step": 1, "epochs": 1})
        rising = scripted([float(i) for i in range(100)])  # so that the last weights are kept
        train(model, toy_lists(), score, loss, rising, settings)
        weights.append(model.weight.detach().clone())
    assert torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[0], weights[2])


def test_every_list_is_used_once_per_epoch_in_a_new_order() -> None:
    seen: list[str] = []

    def spy(model: torch.nn.Module, item: QueryList) -> torch.Tensor:
        seen.append(item.query)
        return score(model, item)

    settings = TrainConfig(**{**vars(CONFIG), "lists_per_step": 3, "epochs": 2})
    result = train(toy_model(), toy_lists(), spy, loss, lambda m: 0.0, settings)
    first, second = seen[:8], seen[8:]
    assert sorted(first) == sorted(second) == [str(i) for i in range(8)]
    assert first != second
    assert [row["step"] for row in updates(result)] == [1, 2, 3, 4, 5, 6]  # 3 + 3 + 2, twice


def test_it_evaluates_before_training_and_after_the_last_step_but_never_twice() -> None:
    result = train(
        toy_model(),
        toy_lists(),
        score,
        loss,
        lambda m: 0.0,
        TrainConfig(**{**vars(CONFIG), "eval_every": 3, "epochs": 1}),
    )
    assert [row["step"] for row in evaluations(result)] == [0, 3, 4]
    result = train(toy_model(), toy_lists(), score, loss, lambda m: 0.0, CONFIG)
    assert [row["step"] for row in evaluations(result)] == list(range(0, 17, 2))


def test_it_stops_early_and_restores_the_best_weights() -> None:
    kept: list[dict[str, torch.Tensor]] = []
    next_metric = scripted([0.1, 0.5, 0.5, 0.4, 0.9])  # a tie is not a new best

    def evaluate(model: torch.nn.Module) -> float:
        kept.append(copy.deepcopy(model.state_dict()))
        return next_metric(model)

    model = toy_model()
    settings = TrainConfig(**{**vars(CONFIG), "patience": 2})
    result = train(model, toy_lists(), score, loss, evaluate, settings)
    assert (result.best_step, result.best_metric, result.stopped_early) == (2, 0.5, True)
    assert len(kept) == 4 and updates(result)[-1]["step"] == 6
    assert torch.equal(model.weight, kept[1]["weight"])
    assert not torch.equal(kept[3]["weight"], kept[1]["weight"])


def test_a_model_that_only_gets_worse_is_left_as_it_was() -> None:
    model = toy_model()
    worse = scripted([1.0 - i / 100 for i in range(50)])
    result = train(model, toy_lists(), score, loss, worse, CONFIG)
    assert (result.best_step, result.best_metric, result.stopped_early) == (0, 1.0, False)
    assert torch.equal(model.weight, toy_model().weight)


def test_learning_rate_warms_up_and_then_falls() -> None:
    settings = TrainConfig(**{**vars(CONFIG), "warmup_steps": 4})
    result = train(toy_model(), toy_lists(), score, loss, lambda m: 0.0, settings)
    rates = [row["learning_rate"] for row in updates(result)]
    assert len(rates) == 16 and max(rates) == pytest.approx(0.1) == rates[3]
    assert rates[:4] == sorted(rates[:4]) and rates[3:] == sorted(rates[3:], reverse=True)
    assert min(rates) >= 0 and rates[-1] < 0.02


def test_train_mode_for_learning_and_eval_mode_for_evaluating() -> None:
    modes: dict[str, set[tuple[bool, bool]]] = {"score": set(), "evaluate": set()}

    def spy_score(model: torch.nn.Module, item: QueryList) -> torch.Tensor:
        modes["score"].add((model.training, torch.is_grad_enabled()))
        return score(model, item)

    def spy_evaluate(model: torch.nn.Module) -> float:
        modes["evaluate"].add((model.training, torch.is_grad_enabled()))
        return 0.0

    train(toy_model(), toy_lists(), spy_score, loss, spy_evaluate, CONFIG)
    assert modes == {"score": {(True, True)}, "evaluate": {(False, False)}}


def test_the_loss_of_a_step_is_the_mean_over_its_lists() -> None:
    settings = TrainConfig(**{**vars(CONFIG), "lists_per_step": 8, "epochs": 1})
    result = train(toy_model(), toy_lists(), score, loss, lambda m: 0.0, settings)
    model = toy_model()
    expected = sum(loss(score(model, x), x).item() for x in toy_lists()) / 8
    assert updates(result)[0]["loss"] == pytest.approx(expected)


def test_log_receives_the_history_row_by_row() -> None:
    rows: list[dict[str, float]] = []
    result = train(toy_model(), toy_lists(), score, loss, lambda m: 0.0, CONFIG, rows.append)
    assert rows == result.history and len(evaluations(result)) == 9
    assert updates(result)[0].keys() == {"step", "epoch", "loss", "learning_rate"}


def test_a_broken_loss_stops_the_run_before_it_reaches_the_weights() -> None:
    model = toy_model()
    with pytest.raises(FloatingPointError):
        train(model, toy_lists(), score, lambda s, x: s.sum() * float("nan"), accuracy, CONFIG)
    assert torch.isfinite(model.weight).all()


def test_no_lists_is_an_error() -> None:
    with pytest.raises(ValueError):
        train(toy_model(), [], score, loss, accuracy, CONFIG)


def test_mixed_precision_computes_in_float16_and_still_learns() -> None:
    types = set()

    def spy(model: torch.nn.Module, item: QueryList) -> torch.Tensor:
        scores = score(model, item)
        types.add(scores.dtype)
        return scores.float()

    model = toy_model()
    settings = TrainConfig(**{**vars(CONFIG), "mixed_precision": True, "epochs": 12})
    # The scaler skips the first few updates, until its factor no longer overflows.
    result = train(model, toy_lists(), spy, loss, accuracy, settings)
    assert torch.float16 in types and model.weight.dtype == torch.float32
    assert result.best_metric == 1.0


def test_gradients_are_clipped_at_their_real_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scaler makes gradients thousands of times larger. Clipping must not see that."""
    norms = []
    clip = torch.nn.utils.clip_grad_norm_

    def spy(parameters: Iterator[torch.nn.Parameter], limit: float) -> torch.Tensor:
        norms.append(float(clip(parameters, limit)))
        return torch.tensor(norms[-1])

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    settings = TrainConfig(**{**vars(CONFIG), "mixed_precision": True})
    train(toy_model(), toy_lists(), score, lambda s, x: loss(s.float(), x), accuracy, settings)
    finite = [norm for norm in norms if norm < float("inf")]
    assert len(finite) > 8 and max(finite) < 10
