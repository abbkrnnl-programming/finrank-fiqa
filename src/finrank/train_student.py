"""Train a small reranker on lists of documents. The loop itself is still to be written by hand."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class QueryList:
    """One question with its training documents. All lists have the same length."""

    query: str
    documents: list[str]
    labelled: list[bool]  # a person marked the document as relevant
    negative: list[bool]  # may be used as a negative: not labelled and not removed by the filter
    teacher: list[float]


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float
    epochs: int
    lists_per_step: int  # the gradients of this many lists are averaged before one update
    warmup_steps: int
    eval_every: int  # in steps
    patience: int  # evaluations in a row without a new best metric
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    mixed_precision: bool = False  # float16 autocast with a gradient scaler, only on a GPU
    seed: int = 0


@dataclass
class TrainResult:
    best_step: int  # 0 = the model before training
    best_metric: float
    stopped_early: bool
    history: list[dict[str, float]] = field(default_factory=list)


Score = Callable[["torch.nn.Module", QueryList], "torch.Tensor"]
Loss = Callable[["torch.Tensor", QueryList], "torch.Tensor"]


def train(
    model: "torch.nn.Module",
    lists: list[QueryList],
    score: Score,
    loss: Loss,
    evaluate: Callable[["torch.nn.Module"], float],
    config: TrainConfig,
    log: Callable[[dict[str, float]], None] = lambda row: None,
) -> TrainResult:
    """Fine-tune `model` in place and leave it with the weights of its best evaluation.

    Arguments:
        model: the student. It is already on the right device.
        lists: the training questions. Held-out, DEV and TEST questions must not be in here.
        score: `score(model, item)` gives one score per document of a list, with gradients.
        loss: `loss(scores, item)` gives one number for the list. It decides what labels, teacher
            scores and the filter are used for, so the loop does not look at them.
        evaluate: nDCG@10 on the held-out TRAIN questions, higher is better.
        config: see TrainConfig.
        log: receives every history row as soon as it exists, so that a crash loses nothing.

    Steps:
        1. Seed PyTorch and the shuffling with `config.seed`. The same seed gives the same result.
        2. Evaluate before training. This is step 0 and the first best metric.
        3. In every epoch, shuffle the lists and use each one exactly once, `lists_per_step` at a
           time. The last group may be smaller.
        4. For each group: average the losses, backpropagate, clip the gradient norm to
           `max_grad_norm`, and make one AdamW update.
        5. The learning rate rises linearly to `learning_rate` over `warmup_steps` and then falls
           linearly towards 0 at the last planned step.
        6. Evaluate every `eval_every` steps and after the last step, but never twice at one step.
           If the metric is a new best, keep a copy of the weights. A tie is not a new best.
        7. Stop after `patience` evaluations in a row without a new best.
        8. Load the best weights back into the model, also if they are those of step 0.

    The model is in train mode while it learns and in eval mode, without gradients, while it is
    evaluated.

    History: one row per update with `step`, `epoch`, `loss` and `learning_rate`, and one row per
    evaluation with `step` and `metric`. Steps count from 1.

    Raises:
        ValueError: `lists` is empty.
        FloatingPointError: a loss is NaN or infinite. The weights are not updated with it.
    """
    raise NotImplementedError("The training loop is written by hand, see reports/v3_plan.md.")
