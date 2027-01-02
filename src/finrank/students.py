"""The small rerankers considered for v3, with fixed revisions."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

MAX_LENGTH = 512  # tokens of question and document together
BATCH_SIZE = 8  # on this Mac's CPU
# name -> (Hugging Face id, revision)
MODELS: dict[str, tuple[str, str]] = {
    "minilm-l6": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "ettin-17m": (
        "cross-encoder/ettin-reranker-17m-v1",
        "9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6",
    ),
    "ettin-32m": (
        "cross-encoder/ettin-reranker-32m-v1",
        "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd",
    ),
    "ettin-68m": (
        "cross-encoder/ettin-reranker-68m-v1",
        "d166fa88ddde3c42bc3ee92f7df476d941c8204a",
    ),
}


def load_student(name: str, device: str = "cpu") -> "CrossEncoder":
    """The published model. It returns raw scores."""
    # Imported here so that the rest of this module can be used without loading PyTorch.
    import torch
    from sentence_transformers import CrossEncoder

    model, revision = MODELS[name]
    return CrossEncoder(
        model,
        revision=revision,
        max_length=MAX_LENGTH,
        model_kwargs={"dtype": "float32", "attn_implementation": "sdpa"},
        activation_fn=torch.nn.Identity(),
        device=device,
    )


def predict(model: "CrossEncoder", pairs: list[tuple[str, str]]) -> np.ndarray:
    return model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False).astype(np.float32)
