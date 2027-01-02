"""Collect everything the live service needs in artifacts/service. Loads no labels.

Documents, DenseOn's vectors, the DenseOn model and the v3 reranker. The folder holds FiQA texts, so
it stays out of git and out of the Docker image; mount it instead. Needs the imported Kaggle vectors
(artifacts/embedders). Our trained weights are not published: without them, the published ettin-17m
is used with its own frozen weight.
"""

import json
import sys

import numpy as np

from finrank import embedders
from finrank.data import load_corpus
from finrank.runs import ROOT, git_state
from finrank.service import DATA_DIR, load_engine
from finrank.student_import import ARTIFACT_DIR as STUDENTS
from finrank.students import load_student


def main() -> None:
    final = json.loads((ROOT / "reports" / "v3_final.json").read_text())
    scores = json.loads((ROOT / "reports" / "v3_runs" / "summary.json").read_text())
    # Of the three seeds, the one with the best held-out TRAIN score, as in the v3 latency report.
    seed = max(final["trained"]["runs"], key=scores["held_out_ndcg@10"].__getitem__)
    weights = STUDENTS / seed / "weights.safetensors"

    corpus = load_corpus()
    doc_ids, vectors, _ = embedders.load_vectors("denseon")
    if doc_ids != list(corpus):
        sys.exit("The imported vectors do not match the corpus.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "meta.json").unlink(missing_ok=True)  # written last: it marks a complete folder
    np.save(DATA_DIR / "vectors.npy", vectors)
    (DATA_DIR / "documents.json").write_text(json.dumps(corpus))
    embedders.load_model("denseon").save_pretrained(str(DATA_DIR / "encoder"))

    reranker = load_student(final["model"])
    if weights.exists():
        from safetensors.torch import load_file

        reranker.load_state_dict(load_file(weights))
    else:
        print("No trained weights here: using the published reranker.")
    reranker.save_pretrained(str(DATA_DIR / "reranker"))
    group = "trained" if weights.exists() else "untrained"
    meta = {
        "documents": len(corpus),
        "reranker": seed if weights.exists() else f"{final['model']}_untrained",
        "reranker_weight": final[group]["weight"],
    } | git_state()
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    load_engine()  # must load and answer a query
    size = sum(f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file())
    print(f"{DATA_DIR}: {len(corpus)} documents, {size / 1e6:.0f} MB, {meta['reranker']}")


if __name__ == "__main__":
    main()
