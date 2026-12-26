# finrank-fiqa

Hybrid retrieval + learning-to-rank on BEIR FiQA-2018 with honest evaluation.
Successor of my old project fintrust-search (failed because heuristic labels leaked into content features).

**Hardware:** Apple Silicon Mac, 16 GB RAM, no CUDA. PyTorch runs on CPU locally (MPS does not work with our PyTorch on macOS 14). GPU steps run on Kaggle.

**Stack:** Python 3.11, bm25s, sentence-transformers, numpy, pystemmer, lightgbm, ranx (or pytrec_eval), ir_datasets, fastapi, pytest, ruff. No Java, no MLflow, no FAISS.

## Hard rules

1. Never invent or estimate numbers. Every number in README must come from a run file in `runs/` or a report in `reports/`.
2. All hyperparameters (BM25 k1/b, fusion alpha, RRF k, rerank depth, LightGBM params) are tuned on the DEV split only. The TEST split is evaluated once per final system, by `scripts/eval_test.py`, never inside tuning loops. Add a guard that raises if test qrels are loaded inside tuning code.
3. Every run is saved as a TREC run file in `runs/<system>.trec` plus a JSON with config, git hash, seed, timing.
4. Every stage gets a pytest test (metrics on toy data, fusion on toy data, no test qrels in training pairs).
5. Keep `NOTES.md`: after each task, append a plain-language explanation (for a student preparing for interviews) of WHAT was built, WHY this design, the key formula, and what the results mean. Include pitfalls you hit.
6. Small, readable code over clever code. Type hints. One module per stage in `src/finrank/`.

## Hybrid setup (Mac + Kaggle)

- **Who runs what.** Claude writes all code and runs everything light on this Mac. The user runs the GPU steps (corpus encoding, cross-encoder scoring) on Kaggle.
- **Dense search** is exact NumPy search: normalized float32 vectors, dot product, `argpartition`, then sort. This replaces FAISS everywhere.
- **BM25 baseline** for all later stages is the dev-tuned one (k1 = 0.9, b = 0.7, from `reports/bm25_tuning.json`), whatever its TEST score is.
- **First stage** for reranking is bge-small alone, top 100, chosen on DEV (`reports/fusion_dev.json`). Fusion did not beat it significantly.
- **LightGBM runs in its own process** and reads features saved to disk. Never import it together with PyTorch: their OpenMP copies crash or hang.
- **Kaggle notebooks** live in `kaggle/`, are self-contained and work with "Run All". Each one must:
  - pin package versions and download the data itself;
  - first run a 100-item check and stop if it fails;
  - save checkpoints;
  - write one output zip with the results plus a JSON (config, git hash, seed, GPU, timing). The git hash is a constant set when the notebook is generated.
- **Importing.** Kaggle output enters the project only through `scripts/import_kaggle.py`, which checks row counts, ids, vector size, NaN, and that 50 documents re-encoded on this Mac match with cosine > 0.999. For reranker scores, 50 pairs per model re-scored on this Mac must differ by less than 0.01.
- **Latency** numbers are measured on this Mac's CPU, never on Kaggle.

## Layout

- `src/finrank/`: library code, one module per stage
- `tests/`: pytest tests, toy data only
- `scripts/`: command-line entry points
- `kaggle/`: GPU notebooks, run by the user on Kaggle. Edit the `.py`, commit, then run `scripts/build_notebook.py` to make the `.ipynb`
- `artifacts/`: imported embeddings and reranker scores (not in git)
- `runs/`: `<system>.trec` + `<system>.json`
- `reports/`: metric tables and analysis generated from runs

## Commands

```bash
brew install libomp      # once per Mac: LightGBM needs this system library
uv sync                  # create .venv and install everything
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
```
