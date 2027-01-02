# finrank-fiqa

Hybrid retrieval + learning-to-rank on BEIR FiQA-2018 with honest evaluation.
Successor of [fintrust-search](https://github.com/abbkrnnl-programming/fintrust-search) (commit `6fecae7`), a university team project. A local folder with the same name is a different version; do not use it.

- **Fact:** its labels came from a text rule (first query word + any other query word + at least 20 words), not from human judgments.
- **Fact:** nDCG@10 rose from 0.072 to 0.227, mostly from content features. Social (p = 0.69) and graph features (p = 0.35) gave no significant nDCG@10 gain.
- **Suspicion, not proven:** content features may partly predict the labelling rule.
- **Conclusion:** the score measured agreement with the rule, not real relevance. That is why this project uses human labels.

**Hardware:** Apple Silicon Mac, 8 GB RAM, no CUDA. PyTorch runs on CPU locally (MPS does not work with our PyTorch on macOS 14). GPU steps run on Kaggle.

**Stack:** Python 3.11, bm25s, sentence-transformers, numpy, pystemmer, lightgbm, ranx (or pytrec_eval), ir_datasets, fastapi, pytest, ruff. No Java, no MLflow, no FAISS.

## Hard rules

1. Never invent or estimate numbers. Every number in README must come from a run file in `runs/` or a report in `reports/`.
2. All hyperparameters (BM25 k1/b, fusion alpha, RRF k, rerank depth, LightGBM params) are tuned on the DEV split only. The TEST split is evaluated once per final system, by `scripts/eval_test.py`, never inside tuning loops. Add a guard that raises if test qrels are loaded inside tuning code.
3. Every run is saved as a TREC run file in `runs/<system>.trec` plus a JSON with config, git hash, seed, timing.
4. Every stage gets a pytest test (metrics on toy data, fusion on toy data, no test qrels in training pairs).
5. Keep `NOTES.md`: after each task, append a plain-language explanation (for a student preparing for interviews) of WHAT was built, WHY this design, the key formula, and what the results mean. Include pitfalls you hit.
6. Small, readable code over clever code. Type hints. One module per stage in `src/finrank/`.

## Git

- Commit each finished step separately, with a clear message.
- After each finished v2 stage: push `v2`, merge it into `main` with a normal merge commit (`git merge --no-ff v2`, no squash, no rebase) and push `main`. Then check that CI is green.
- CI (`.github/workflows/ci.yml`) runs ruff and pytest without downloads. Tests use toy data. Skip a test that needs a model or dataset.
- The user is the only author. No co-author or tool lines in commits.

## Hybrid setup (Mac + Kaggle)

- **Who runs what.** Claude writes all code and runs everything light on this Mac. The user runs the GPU steps (corpus encoding, cross-encoder scoring) on Kaggle.
- **Dense search** is exact NumPy search: normalized float32 vectors, dot product, `argpartition`, then sort. This replaces FAISS everywhere.
- **BM25 baseline** for all later stages is the dev-tuned one (k1 = 0.9, b = 0.7, from `reports/bm25_tuning.json`), whatever its TEST score is.
- **First stage** for reranking is bge-small alone, top 100, chosen on DEV (`reports/fusion_dev.json`). Fusion did not beat it significantly.
- **Final systems**, chosen on DEV by `reports/selection_rules.md`: `bge-m3@100` (dense + bge-reranker-v2-m3 on the top 100) for best quality, dense alone under 500 ms. TEST has been used for them; do not change the choice because of TEST scores.
- **README tables and plot** are generated: change a report, then run `scripts/build_readme.py`. Never type numbers into the tables.
- **Error analysis** uses DEV queries only, never single TEST queries. Verdicts in `reports/v2_error_verdicts.json` are written by the user: never fill them in or suggest them. Full texts stay in `artifacts/` (not in git).
- **v2** happens on the branch `v2`, with DEV and TRAIN only. TEST has been used once for the frozen v2 systems. A new system needs new rules on DEV and its own single TEST evaluation. The embedder is chosen by `reports/v2_selection_rules.md`; TRAIN scores are only a memorization check. Chosen: DenseOn (`reports/v2_embedders.json`). Settings and prompts are in `src/finrank/embedders.py`.
- **v2 systems** are chosen by `reports/v2_stage2_rules.md`. Fast system: DenseOn alone (`reports/v2_fusion.json`; fusion with BM25 was not significantly better). Ensembles and simplicity: `reports/v2_ensemble_rules.md`. Quality system, frozen in `reports/v2_final.json`: `qwen+denseon@20` = 0.6 * z(Qwen3-Reranker-4B) + 0.4 * z(DenseOn) on DenseOn's top 20 (`reports/v2_rerankers.json`). Do not change it because of TEST scores. Both v2 systems have been evaluated on TEST (`reports/v2_test_plan.md`, `reports/v2_test_comparison.json`); do not evaluate them again or change them. The notebook scored the top 50, the system uses only the top 20. Settings and prompts are in `src/finrank/rerank_v2.py`.
- **v3** happens on the branch `v3` by `reports/v3_plan.md` (approved 2026-12-31, scope reduced 2027-01-01 before any training). TEST was not used for any choice. All choices use 500 held-out TRAIN queries; DEV is used once, for the final comparison, including the blend weight by cross-validation. Fixed: filter threshold 3.29, learning rate 3e-5, no search. No LoRA. Weights are not published. `train()` in `src/finrank/train_student.py` is the user's own loop: keep their code, structure and comments.
- **v3 result** (`reports/v3_dev.md`, `reports/v3_latency.json`): `ettin-17m_both` blended with DenseOn at depth 50 (weight 0.2) is a success by the rules, but the training did not significantly help the blended system. DEV is used up for v3: no more training, thresholds or weights. TEST has been used once for it (`reports/v3_test_plan.md`, `reports/v3_test_comparison.json`). v3 is closed: do not evaluate or change it again. There is no v4. Live system: DenseOn alone.
- **Service** (branch `api`): `src/finrank/service.py` (engine) and `src/finrank/api.py` (HTTP). Data comes from `scripts/build_service_data.py` in `artifacts/service` and is mounted into the container: never put FiQA texts, vectors or models in git or in the image. The image installs only the dependency group `service`. Load test: `scripts/load_test.py`, on mains power only.
- **Training notebook:** `kaggle/07_train_students.ipynb` holds TRAIN labels and teacher scores, so it is git-ignored. Never commit it. It runs the project's own files (`student_runs.py` and others), packed by `scripts/build_notebook.py`.
- **LightGBM runs in its own process** and reads features saved to disk. Never import it together with PyTorch: their OpenMP copies crash or hang.
- **Kaggle notebooks** live in `kaggle/`, are self-contained and work with "Run All". Each one must:
  - pin package versions and download the data itself;
  - first run a 100-item check and stop if it fails;
  - save checkpoints;
  - write one output zip with the results plus a JSON (config, git hash, seed, GPU, timing). The git hash is a constant set when the notebook is generated.
- **Importing.** Kaggle output enters the project only through `scripts/import_kaggle.py`, which checks row counts, ids, vector size, NaN, and that 50 documents re-encoded on this Mac match with cosine > 0.999. For reranker scores, 50 pairs per model re-scored on this Mac must differ by less than 0.01. For the v2 embedders, 50 documents and 50 queries per model must match with cosine > 0.999. The v2 rerankers run in float16: against float32 they may differ by less than 0.5 with a correlation above 0.999. On this Mac, bge is re-scored in float32 (50 pairs, limit 0.01) and mxbai in float16 (10 pairs). Qwen3-Reranker-4B does not fit and is checked only on Kaggle.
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
