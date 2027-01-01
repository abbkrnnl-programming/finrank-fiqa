"""One training or scoring run of a v3 student, and the choices between runs.

kaggle/07_train_students.py starts this file once per run, each in its own process on its own GPU:

    python -m finrank.student_runs data.json spec.json output_folder

result.json is written last, so a folder that has it is complete.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from finrank.evaluate import Qrels, ndcg_at_10, rank_documents
from finrank.students import load_student
from finrank.train_student import Loss, QueryList, TrainConfig, train

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

Spec = dict[str, Any]
CONFIG: dict[str, Any] = {
    "learning_rate": 3e-5,
    "epochs": 2,
    "lists_per_step": 8,
    "warmup_share": 0.1,
    "evaluations_per_epoch": 4,
    "patience": 4,
    "mixed_precision": True,
}
RECIPES = ("labels", "teacher", "both")  # a tie goes to the first
CONTROL, FAST = "minilm-l6", "ettin-17m"
SEEDS = (0, 1, 2)
CLOSE = 0.002  # within this, the faster student is the finalist
PARTS = 2  # a list is scored in this many parts, short documents first, to save padding
SCORE_BATCH = 64


# --- Losses ---


def labels_loss(scores: torch.Tensor, item: QueryList) -> torch.Tensor:
    """Each labelled document against all negatives: -log softmax, then the mean."""
    labelled = scores[torch.tensor(item.labelled, device=scores.device)]
    negative = scores[torch.tensor(item.negative, device=scores.device)]
    if not len(labelled) or not len(negative):
        return scores.sum() * 0.0  # nothing to compare
    rows = torch.cat([labelled[:, None], negative.expand(len(labelled), -1)], dim=1)
    return -torch.log_softmax(rows, dim=1)[:, 0].mean()


def teacher_loss(scores: torch.Tensor, item: QueryList) -> torch.Tensor:
    """KL divergence from the teacher's softmax over the list to the student's."""
    target = torch.log_softmax(torch.tensor(item.teacher, device=scores.device), dim=0)
    return (target.exp() * (target - torch.log_softmax(scores, dim=0))).sum()


def both_loss(scores: torch.Tensor, item: QueryList) -> torch.Tensor:
    return (labels_loss(scores, item) + teacher_loss(scores, item)) / 2


LOSSES: dict[str, Loss] = {"labels": labels_loss, "teacher": teacher_loss, "both": both_loss}


# --- The plan of runs ---


def run_name(student: str, recipe: str | None, seed: int = 0, use_filter: bool = True) -> str:
    if recipe is None:
        return f"{student}_untrained"
    return f"{student}_{recipe}{'' if use_filter else '_no-filter'}_seed{seed}"


def spec(
    student: str,
    recipe: str | None,
    seed: int = 0,
    use_filter: bool = True,
    dev: bool = False,
) -> Spec:
    """recipe None = the published model, only scored. dev = also score the DEV pairs."""
    name = run_name(student, recipe, seed, use_filter)
    keys = {"student": student, "recipe": recipe, "seed": seed, "filter": use_filter, "dev": dev}
    return {"name": name} | keys


def first_round() -> list[Spec]:
    recipes = [spec(CONTROL, recipe) for recipe in RECIPES]
    return [*recipes, spec(CONTROL, None, dev=True), spec(FAST, None, dev=True)]


def best_recipe(held_out: dict[str, float], recipes: tuple[str, ...] = RECIPES) -> str:
    return max(recipes, key=lambda recipe: held_out[run_name(CONTROL, recipe)])


def second_round(held_out: dict[str, float]) -> list[Spec]:
    """Ettin with the best recipe, and the best recipe that uses labels without the filter."""
    with_labels = best_recipe(held_out, ("labels", "both"))
    return [
        spec(FAST, best_recipe(held_out), dev=True),
        spec(CONTROL, with_labels, use_filter=False),
    ]


def finalist(held_out: dict[str, float]) -> str:
    recipe = best_recipe(held_out)
    lead = held_out[run_name(CONTROL, recipe)] - held_out[run_name(FAST, recipe)]
    return CONTROL if lead > CLOSE else FAST


def third_round(held_out: dict[str, float]) -> list[Spec]:
    """More seeds for the finalist."""
    recipe = best_recipe(held_out)
    return [spec(finalist(held_out), recipe, seed, dev=True) for seed in SEEDS[1:]]


def choices(held_out: dict[str, float]) -> dict[str, str]:
    return {"recipe": best_recipe(held_out), "finalist": finalist(held_out)}


def dev_runs(held_out: dict[str, float]) -> list[str]:
    """The runs whose DEV scores are needed. All others never see DEV."""
    later = [*first_round(), *second_round(held_out), *third_round(held_out)]
    return [run_name(CONTROL, best_recipe(held_out)), *(s["name"] for s in later if s["dev"])]


# --- Scoring ---


def list_scores(model: "CrossEncoder", item: QueryList) -> torch.Tensor:
    """One raw score per document, with gradients."""
    order = sorted(range(len(item.documents)), key=lambda i: len(item.documents[i]))
    size = -(-len(order) // PARTS)
    scores = []
    for start in range(0, len(order), size):
        pairs = [(item.query, item.documents[i]) for i in order[start : start + size]]
        features = model.preprocess(pairs)
        features = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in features.items()}
        scores.append(model(features)["scores"].view(-1))
    position = torch.tensor(np.argsort(order), device=model.device)
    return torch.cat(scores).float()[position]


def score_rows(
    model: "CrossEncoder", data: dict[str, Any], rows: dict[str, list[str]], half: bool = False
) -> np.ndarray:
    """Raw scores, shape (questions, depth)."""
    pairs = [(data["queries"][q], data["corpus"][d]) for q, docs in rows.items() for d in docs]
    with torch.autocast(model.device.type, dtype=torch.float16, enabled=half):
        scores = model.predict(pairs, batch_size=SCORE_BATCH, show_progress_bar=False)
    return scores.astype(np.float32).reshape(len(rows), -1)


def mean_ndcg(scores: np.ndarray, rows: dict[str, list[str]], labels: Qrels) -> float:
    """nDCG@10 of the student alone."""
    values = []
    for (q, documents), row in zip(rows.items(), scores, strict=True):
        ranking = rank_documents(dict(zip(documents, row.tolist(), strict=True)))
        values.append(ndcg_at_10(ranking, labels[q]))
    return float(np.mean(values))


# --- One run ---


def make_lists(data: dict[str, Any], use_filter: bool) -> list[QueryList]:
    return [
        QueryList(
            query=data["queries"][row["query"]],
            documents=[data["corpus"][d] for d in row["documents"]],
            labelled=[bool(x) for x in row["labelled"]],
            negative=[
                not x and not (use_filter and y)
                for x, y in zip(row["labelled"], row["removed"], strict=True)
            ],
            teacher=row["teacher"],
        )
        for row in data["train"]
    ]


def train_config(lists: int, seed: int) -> TrainConfig:
    steps = -(-lists // CONFIG["lists_per_step"])
    return TrainConfig(
        learning_rate=CONFIG["learning_rate"],
        epochs=CONFIG["epochs"],
        lists_per_step=CONFIG["lists_per_step"],
        warmup_steps=round(CONFIG["warmup_share"] * steps * CONFIG["epochs"]),
        eval_every=-(-steps // CONFIG["evaluations_per_epoch"]),
        patience=CONFIG["patience"],
        mixed_precision=CONFIG["mixed_precision"],
        seed=seed,
    )


def execute(data: dict[str, Any], spec: Spec, folder: Path) -> None:
    """Train if there is a recipe, then score in float32. Everything is saved in the folder."""
    from safetensors.torch import load_file, save_file

    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    model = load_student(spec["student"], "cuda" if torch.cuda.is_available() else "cpu")
    result: dict[str, Any] = {"spec": spec}
    weights = folder / "weights.safetensors"
    if "weights_from" in spec:  # only more scores for a finished run
        model.load_state_dict(load_file(folder.parent / spec["weights_from"] / weights.name))
    elif spec["recipe"]:
        lists = make_lists(data, spec["filter"])
        config = train_config(len(lists), spec["seed"])
        with (folder / "history.jsonl").open("w") as file:

            def log(row: dict[str, float]) -> None:
                file.write(json.dumps(row) + "\n")
                file.flush()
                if "metric" in row:
                    print(f"step {row['step']}: nDCG@10 {row['metric']:.4f}", flush=True)

            def evaluate(model: "CrossEncoder") -> float:
                scores = score_rows(model, data, data["held_out"], CONFIG["mixed_precision"])
                return mean_ndcg(scores, data["held_out"], data["held_out_labels"])

            loss = LOSSES[spec["recipe"]]
            outcome = train(model, lists, list_scores, loss, evaluate, config, log)
        result |= {
            "train_config": vars(config),
            "best_step": outcome.best_step,
            "best_metric_in_training": outcome.best_metric,
            "stopped_early": outcome.stopped_early,
            "history": outcome.history,
        }
        save_file({k: v.contiguous().cpu() for k, v in model.state_dict().items()}, weights)
    model.eval()
    splits = ["dev"] if "weights_from" in spec else ["held_out"] + ["dev"] * spec["dev"]
    for split in splits:
        scores = score_rows(model, data, data[split])
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"{split}: NaN or infinite scores")
        np.save(folder / f"{split}.npy", scores)
        if split == "held_out":
            result["held_out_ndcg@10"] = mean_ndcg(scores, data[split], data["held_out_labels"])
    result["seconds"] = time.time() - started
    temporary = folder / "result.tmp"
    temporary.write_text(json.dumps(result, indent=1))
    os.replace(temporary, folder / "result.json")


# --- Smoke test ---

SMOKE_LISTS = 16
SMOKE_EPOCHS = 10
SMOKE_QUESTIONS = 20
MAX_DIFFERENCE = 0.5  # between float16 and float32 scores
QUESTION = "How are stock dividends taxed?"
GOOD = "Dividends are taxed as income. Qualified dividends get the lower capital gains tax rate."
BAD = "Preheat the oven and bake the bread for forty minutes."


def smoke_test(data: dict[str, Any], student: str, folder: Path) -> None:
    """A few minutes that find most problems: wrong model, NaN, memory, no learning, no speed."""
    folder.mkdir(parents=True, exist_ok=True)
    model = load_student(student, "cuda" if torch.cuda.is_available() else "cpu")
    example = {"queries": {"q": QUESTION}, "corpus": {"good": GOOD, "bad": BAD}}
    good, bad = score_rows(model, example, {"q": ["good", "bad"]})[0].tolist()
    if good <= bad + 1:
        raise ValueError(f"the good answer has {good}, the bad one {bad}")

    questions = dict(list(data["held_out"].items())[:SMOKE_QUESTIONS])
    started = time.time()
    full = score_rows(model, data, questions)
    seconds_per_pair = (time.time() - started) / full.size
    difference = float(np.abs(score_rows(model, data, questions, half=True) - full).max())
    if not difference < MAX_DIFFERENCE:
        raise ValueError(f"float16 and float32 scores differ by {difference}")

    lists = make_lists(data, True)
    order = np.random.default_rng(0).permutation(len(lists)).tolist()
    longest = max(order, key=lambda i: max(map(len, lists[i].documents)))
    sample = [lists[i] for i in [longest, *order][:SMOKE_LISTS]]
    steps = SMOKE_EPOCHS * SMOKE_LISTS // CONFIG["lists_per_step"]
    config = TrainConfig(
        learning_rate=CONFIG["learning_rate"],
        epochs=SMOKE_EPOCHS,
        lists_per_step=CONFIG["lists_per_step"],
        warmup_steps=2,
        eval_every=steps,
        patience=steps,
        mixed_precision=CONFIG["mixed_precision"],
    )
    started = time.time()
    # The made-up metric rises, so the trained weights are kept.
    metric = iter(range(steps))
    outcome = train(model, sample, list_scores, both_loss, lambda m: next(metric), config)
    seconds_per_list = (time.time() - started) / (SMOKE_EPOCHS * len(sample))
    losses = [row["loss"] for row in outcome.history if "loss" in row]
    part = len(losses) // SMOKE_EPOCHS
    first, last = float(np.mean(losses[:part])), float(np.mean(losses[-part:]))
    if not last < first:
        raise ValueError(f"the loss does not fall: {first} to {last}")
    result = {
        "good": good,
        "bad": bad,
        "float16_against_float32": difference,
        "first_loss": first,
        "last_loss": last,
        "seconds_per_list": seconds_per_list,
        "seconds_per_scored_pair": seconds_per_pair,
    }
    (folder / "result.json").write_text(json.dumps(result, indent=1))


def estimated_hours(smoke: dict[str, dict[str, float]], data: dict[str, Any]) -> float:
    """All rounds on two GPUs: twice MiniLM, then the slower student twice, then scoring DEV."""
    lists = len(data["train"]) * CONFIG["epochs"]
    evaluations = CONFIG["epochs"] * CONFIG["evaluations_per_epoch"] + 2  # + before, + at the end
    held_out, dev = (sum(map(len, data[split].values())) for split in ("held_out", "dev"))

    def run(student: str) -> float:
        speed = smoke[student]
        pairs = evaluations * held_out + dev
        return lists * speed["seconds_per_list"] + pairs * speed["seconds_per_scored_pair"]

    slower = max(run(CONTROL), run(FAST))
    scoring = (held_out + 2 * dev) * smoke[CONTROL]["seconds_per_scored_pair"]
    return (2 * run(CONTROL) + 2 * slower + scoring) / 3600


if __name__ == "__main__":
    data_file, spec_file, output = (Path(argument) for argument in sys.argv[1:4])
    loaded, job = json.loads(data_file.read_text()), json.loads(spec_file.read_text())
    if "smoke" in job:
        smoke_test(loaded, job["smoke"], output)
    else:
        execute(loaded, job, output)
