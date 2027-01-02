# finrank-fiqa

[![CI](https://github.com/abbkrnnl-programming/finrank-fiqa/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abbkrnnl-programming/finrank-fiqa/actions/workflows/ci.yml)

Search over financial questions and answers: keyword search, dense retrieval, fusion and
cross-encoder reranking on [BEIR FiQA-2018](https://huggingface.co/datasets/BeIR/fiqa), with an
evaluation that is meant to be trusted. 57,600 documents, human relevance labels, and a test set
that was used once per system.

**In short**

- The final system (v2) reaches nDCG@10 0.581 on TEST: DenseOn embeddings blended with
  Qwen3-Reranker-4B. The first version (v1) reached 0.430. DenseOn alone gets 0.539 in about 33 ms per
  query on a laptop CPU.
- **DenseOn alone is the live system.** A small distilled reranker (v3) gained only 0.008 on TEST for
  about ten times the latency.
- **Read v2 with care:** DenseOn may have seen FiQA during training ([details](#v2-results)).

What v1 showed:

- Dense retrieval (bge-small) is much better than BM25 and answers in about 11 ms on a laptop CPU.
- A large cross-encoder (bge-reranker-v2-m3) improves the ranking further, but needs about 22
  seconds per query on that CPU, far too slow for live search.
- Popular defaults did not help here: RRF fusion was significantly worse than dense alone, and the
  small MiniLM reranker scored lower at every depth (on DEV, significantly at depth 100).

## v1 results on TEST (648 queries)

<!-- results:start -->
| System | nDCG@10 (95% CI) | Published nDCG@10 | MRR@10 | Recall@100 | Latency p50 / p95 |
|---|---|---|---|---|---|
| BM25, default (k1 = 0.9, b = 0.4) | 0.238 (0.214–0.263) | 0.236 | 0.299 | 0.538 | – |
| BM25, tuned (k1 = 0.9, b = 0.7) | 0.252 (0.228–0.277) | – | 0.311 | 0.548 | 3.2 ms / 3.4 ms |
| **Dense: bge-small** (best under 500 ms) | 0.403 (0.375–0.432) | 0.403 | 0.488 | 0.696 | 10.9 ms / 12.2 ms |
| RRF fusion (k = 60) | 0.376\* (0.350–0.404) | – | 0.445\* | 0.694 | 15.7 ms / 17.1 ms |
| Convex fusion (alpha = 0.75) | 0.421\* (0.392–0.450) | – | 0.503 | 0.705 | 15.7 ms / 16.8 ms |
| **Dense + bge-reranker-v2-m3**, depth 100 (best quality) | 0.430\* (0.402–0.458) | – | 0.517 | 0.696 | 22.04 s / max 23.38 s |
<!-- results:end -->

\* significantly different from dense alone (see below; Holm-adjusted p < 0.05). BM25 was not part of
this test. On DEV, dense beat it clearly.

- *Published nDCG@10* is for checking this pipeline, not our result:
  [BEIR paper](https://arxiv.org/abs/2104.08663) for BM25 and the
  [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) for bge-small. "–" means that we have
  no published score to compare with.
- *Latency* is the full time for one query (encode, search, rerank) on an Apple M2 CPU, plugged in,
  over 50 DEV queries. The reranker was timed on only 10, so its maximum is shown instead of p95.
  BM25 default was not part of that measurement.
- Reranking reorders dense's top 100, so it cannot change Recall@100.

Paired randomization tests, corrected together with Holm's method:

<!-- tests:start -->
| Compared with dense alone | Metric | Difference | Wins / losses | p (Holm) | Significant? |
|---|---|---|---|---|---|
| RRF | nDCG@10 | -0.027 | 153 / 202 | 0.008 | **yes, worse** |
| RRF | Recall@100 | -0.003 | 43 / 56 | 0.743 | no |
| RRF | MRR@10 | -0.043 | 102 / 148 | 0.002 | **yes, worse** |
| Convex fusion | nDCG@10 | +0.018 | 167 / 110 | 0.008 | **yes, better** |
| Convex fusion | Recall@100 | +0.009 | 36 / 24 | 0.292 | no |
| Convex fusion | MRR@10 | +0.015 | 103 / 73 | 0.156 | no |
| bge-reranker-v2-m3 | nDCG@10 | +0.027 | 212 / 159 | 0.020 | **yes, better** |
| bge-reranker-v2-m3 | MRR@10 | +0.029 | 143 / 122 | 0.090 | no |
<!-- tests:end -->

The two final systems were chosen on DEV by [rules committed beforehand](reports/selection_rules.md).
Convex fusion missed significance on DEV (Holm-adjusted p = 0.053), so it was not a candidate. On TEST
its gain is significant, for only about 5 ms of extra latency. We report this but do not change the choice
because of it: choosing by TEST scores would make them unreliable.

## v1 quality and latency (DEV, 500 queries)

![nDCG@10 against median latency for ten systems](reports/quality_vs_latency.png)

<!-- dev:start -->
| System (DEV) | nDCG@10 | MRR@10 | Latency p50 / p95 |
|---|---|---|---|
| BM25 | 0.269 | 0.328 | 3.2 ms / 3.4 ms |
| Dense | 0.409 | 0.488 | 10.9 ms / 12.2 ms |
| RRF | 0.381 | 0.462 | 15.7 ms / 17.1 ms |
| Convex | 0.427 | 0.510 | 15.7 ms / 16.8 ms |
| minilm@20 | 0.399 | 0.471 | 0.31 s / 0.38 s |
| minilm@50 | 0.390 | 0.460 | 0.59 s / 0.77 s |
| minilm@100 | 0.383 | 0.453 | 1.18 s / 1.41 s |
| bge-m3@20 | 0.452 | 0.537 | 5.09 s / max 5.50 s |
| bge-m3@50 | 0.455 | 0.538 | 10.44 s / max 12.32 s |
| bge-m3@100 | 0.455 | 0.528 | 22.04 s / max 23.38 s |
<!-- dev:end -->

`minilm@50` means: MiniLM reorders dense's top 50. The bge-m3 rows show the median and the maximum.

- Reranking 20 documents gives nearly the quality of 100 at about a quarter of the latency.
- MiniLM gets worse the more documents it reorders. It was trained on web search queries (MS MARCO),
  which may not fit long financial answers. We did not test that explanation.

[reports/per_query.md](reports/per_query.md) lists wins, losses and the ten worst failures.

## v2 results

Both v2 systems were [frozen on DEV](reports/v2_final.json) and the
[comparisons were fixed](reports/v2_test_plan.md) before any TEST label was loaded for them. They were
evaluated once.

<!-- v2-results:start -->
| System (TEST, 648 queries) | nDCG@10 (95% CI) | MRR@10 | Recall@100 | Latency p50 / p95 |
|---|---|---|---|---|
| v1 fast: bge-small | 0.403 (0.375–0.432) | 0.488 | 0.696 | 10.9 ms / 12.2 ms |
| v1 quality: bge-small + bge-reranker-v2-m3, top 100 | 0.430 (0.402–0.458) | 0.517 | 0.696 | 22.04 s / max 23.38 s |
| **v2 fast: DenseOn** | 0.539 (0.511–0.566) | 0.618 | 0.860 | 32.6 ms / 35.1 ms |
| **v2 quality: DenseOn + Qwen3-Reranker-4B**, top 20 | 0.581 (0.554–0.608) | 0.656 | 0.860 | – |
<!-- v2-results:end -->

Paired randomization tests, corrected together with Holm's method. All seven are significant:

<!-- v2-tests:start -->
| Comparison | Metric | Difference | Wins / losses | p (Holm) |
|---|---|---|---|---|
| v2 quality against v2 fast | nDCG@10 | +0.042 | 222 / 103 | 0.0007 |
| v2 quality against v2 fast | MRR@10 | +0.039 | 129 / 62 | 0.0007 |
| v2 fast against v1 fast | nDCG@10 | +0.135 | 339 / 81 | 0.0007 |
| v2 fast against v1 fast | MRR@10 | +0.130 | 234 / 64 | 0.0007 |
| v2 fast against v1 fast | Recall@100 | +0.163 | 221 / 15 | 0.0007 |
| v2 quality against v1 quality | nDCG@10 | +0.151 | 356 / 60 | 0.0007 |
| v2 quality against v1 quality | MRR@10 | +0.140 | 236 / 53 | 0.0007 |
<!-- v2-tests:end -->

- **The quality system needs a GPU.** Qwen3-Reranker-4B was scored on two Kaggle T4 GPUs and does not fit
  on the 8 GB Mac, so it has no latency here.
- **DenseOn may have seen this data.** Its final training data is not public, and its training mixture was
  explored mostly with BEIR scores, which include FiQA. Its lead over bge-small is not larger on TRAIN than
  on DEV, so there is no sign that it memorized the TRAIN labels. That check cannot detect a model that saw
  the whole dataset, DEV and TEST included. So part of the gain over v1 may not carry over to new data.
  Qwen3-Reranker-4B was not checked for this.

### How v2 was chosen (DEV)

> **These are DEV scores.** They cannot be compared with the TEST tables above.

v2 looked for a better first stage and a better reranker. The rules for
[the embedder](reports/v2_selection_rules.md), for
[the final systems](reports/v2_stage2_rules.md) and for
[ensembles](reports/v2_ensemble_rules.md) were committed before the scores were compared with labels.

<!-- v2:start -->
| System (DEV, 500 queries) | nDCG@10 (95% CI) | Recall@100 | Latency p50 / p95 | Test on nDCG@10 |
|---|---|---|---|---|
| bge-small (v1) | 0.409 (0.377–0.442) | 0.713 | 11.1 ms / 15.5 ms | – |
| gte-modernbert-base | 0.506 (0.472–0.539) | 0.811 | 31.1 ms / 32.9 ms | p = 0.0003 against bge-small |
| Qwen3-Embedding-0.6B | 0.423 (0.391–0.456) | 0.755 | 0.16 s / 0.17 s | p = 0.182 against bge-small |
| **DenseOn** | 0.569 (0.537–0.601) | 0.885 | 32.6 ms / 35.1 ms | p = 0.0003 against bge-small |
| DenseOn + BM25 | 0.574 (0.541–0.605) | 0.886 | – | p = 0.134 against DenseOn |
| Qwen3-Reranker-4B alone, top 20 | 0.561 (0.529–0.592) | 0.885 | – | p = 0.788 against DenseOn |
| **DenseOn + Qwen3-Reranker-4B**, top 20 (chosen) | 0.602 (0.570–0.633) | 0.885 | – | p = 0.002 against DenseOn |
| DenseOn + Qwen3-Reranker-4B, top 50 | 0.605 (0.573–0.636) | 0.885 | – | p = 0.002 against DenseOn |
| DenseOn + all three rerankers, top 20 | 0.599 (0.567–0.631) | 0.885 | – | p = 0.002 against DenseOn |
<!-- v2:end -->

Paired randomization tests, corrected with Holm's method: the three against bge-small together, and the
rerankers together with all 20 candidates. The fusion's latency was not measured, because it could no
longer change the choice.

- **Fast system: DenseOn alone**, for under 500 ms. Adding BM25 was not significantly better, so the
  simpler system stays.
- **Quality system: DenseOn blended with Qwen3-Reranker-4B** on the top 20. No reranker beat DenseOn
  alone, but blending the two did. The top 50 and bigger ensembles were not significantly better, so the
  simplest system stays ([all 20 candidates](reports/v2_rerankers.md)).
- **The largest problem has moved** from finding the answer to ordering the results
  ([diagnosis](reports/v2_diagnosis_fast.md)).

## v3: a small distilled reranker

The v2 quality system needs a GPU. v3 asked whether a small model can learn from it and still answer in
under 500 ms on the laptop CPU. ettin-17m, a small cross-encoder, was trained on TRAIN queries with the
human labels and the scores of the v2 quality system (the teacher). It reorders DenseOn's top 50 and is
blended with DenseOn. The [DEV plan](reports/v3_plan.md) was committed before training, and the
[TEST plan](reports/v3_test_plan.md) with the frozen blend before the single TEST run.

<!-- v3:start -->
| System | nDCG@10 on DEV (95% CI) | nDCG@10 on TEST (95% CI) | Latency p50 / p95 |
|---|---|---|---|
| **DenseOn alone** (live system) | 0.569 (0.537–0.600) | 0.539 (0.511–0.566) | 32.1 ms / 35.5 ms |
| DenseOn + ettin-17m, not trained by us | 0.578 (0.546–0.610) | 0.542 (0.514–0.569) | – |
| DenseOn + ettin-17m, trained by us | 0.580 (0.548–0.611) | 0.547 (0.519–0.574) | 0.30 s / 0.38 s |
| v2 quality, for comparison | 0.602 (0.570–0.633) | 0.581 (0.554–0.608) | – |
<!-- v3:end -->

<!-- v3-tests:start -->
| Trained reranker, blended, against | DEV: difference, p (Holm) | TEST: difference, p (Holm) |
|---|---|---|
| DenseOn alone | +0.011, p = 0.022 | +0.008, p = 0.017 |
| the same without our training | +0.002, p = 0.477 | +0.005, p = 0.043 |
<!-- v3-tests:end -->

The trained model is the mean of three training seeds. DEV scores are cross-validated. Holm's correction
covers all 8 planned tests on DEV and all 4 on TEST.

- **The reranker beats DenseOn alone, but only slightly,** on DEV and on TEST.
- **Training gave no significant gain after blending on DEV. On TEST the gain is significant but very
  small,** and its p-value is close to 0.05. Alone, without blending, the trained model was clearly better
  than before on held-out TRAIN queries, yet still far below DenseOn.
- **Untested hypothesis:** little of the training is left after blending because the teacher already
  contained DenseOn (40% of its score). The student then partly learned what the blend adds anyway.
- **The published ettin-17m had already seen FiQA TRAIN queries.** We did not check whether it also saw TEST
  queries.

**Decision: DenseOn alone is the live system.** The reranker's gain is not worth about ten times the
latency. v3 is closed, and no v4 is planned. Model weights are not published. Details:
[DEV report](reports/v3_dev.md), [TEST report](reports/v3_test_comparison.json), [NOTES.md](NOTES.md).

## How the evaluation is protected

- All settings (BM25 parameters, fusion weight, rerank depth) are chosen on DEV.
- Only `scripts/eval_test.py` can load test labels. It saves all rankings before it reads a label, and
  refuses to evaluate a system twice.
- Every result has a run file in `runs/` and a report in `reports/` with settings and git commit.
- Kaggle output is accepted only if a sample recomputed on this Mac matches. The exception is
  Qwen3-Reranker-4B, which does not fit here. For it, Kaggle compared 100 pairs in two precisions.

## Limitations

- **Incomplete labels.** TEST has 1,706 labels for 648 queries, about 2.6 per query, and
  nobody checked all 57,600 documents. A good answer without a label counts as wrong. This can punish
  a better system, and absolute scores may be too low. Of the reranker's ten worst DEV failures, one
  person judged 4 as missing labels, 3 as real mistakes and 3 as unclear; these are the worst cases,
  so this is not a rate for the dataset.
- **Licence conflict.** The [FiQA organisers](https://sites.google.com/view/fiqa/home) allow
  non-commercial use only, while the [BEIR copy](https://huggingface.co/datasets/BeIR/fiqa) is marked
  CC BY-SA 4.0, which allows commercial use. We follow the stricter terms: research and learning only.
  The dataset itself is not in this repository. `reports/per_query.md` quotes at most 25 words of a
  document and `reports/v2_errors.md` at most 15, with its id. Older commits of `per_query.md` contain longer excerpts.
- **One dataset, one domain.** The results may not hold for other collections.
- **Close results.** The choice between rerank depths rests on differences of at most 0.003 nDCG@10 on DEV.
- **Latency depends on the machine.** These times are for one laptop CPU.
- **Truncation.** The models read at most 512 tokens (the v2 rerankers 1,024), so the end of long answers is ignored.

## What I learned from the predecessor

The predecessor, [fintrust-search](https://github.com/abbkrnnl-programming/fintrust-search), was a
university team project: a search engine for Reddit finance posts, with a learned ranking model on top
of BM25. (Numbers: [reports/fintrust_v1.json](reports/fintrust_v1.json), from commit `6fecae7`.)

**Facts**

- The relevance labels were not human judgments. A text rule made them: a post counted as relevant if
  it contained the first word of the query, any other query word, and at least 20 words.
- nDCG@10 rose from 0.072 (BM25) to 0.227 (full model), mostly because of the content features: BM25 plus
  content alone reached 0.180.
- Social features (p = 0.69) and author graph features (p = 0.35) gave no significant nDCG@10 gain.

**Suspicion, not proven**

- The content features may partly predict the labelling rule, because both are computed from the text
  of the post. That would explain part of the gain. We never tested it.

**Conclusion**

- The score measured agreement with the rule, not real relevance. A better score did not show a better
  search engine. That is why this project uses human labels, keeps TEST apart, and checks known systems
  against published scores first.

## Run the search service

The live system, DenseOn alone, as an HTTP service on the CPU. It needs Docker. After the load
test below, the container used 1.63 GiB of memory.

```bash
uv run python scripts/build_service_data.py
docker build -t finrank-api .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts/service:/data:ro" finrank-api
```

Then ask a question:

```bash
curl http://127.0.0.1:8000/search -H "Content-Type: application/json" -d '{"query": "Is it better to pay off debt or invest?", "top_k": 3}'
```

- The answer holds the id, score and text of each document, and the time of each step.
- `top_k` is 1 to 50 (default 10). `"rerank": true` adds the v3 reranker on the top 50, off by default.
- `GET /health` answers once the models and the index are loaded.
- The first command collects FiQA texts, vectors and models in `artifacts/service`. They are mounted, and
  are neither in git nor in the image. It needs the DenseOn vectors from `kaggle/03_embedders.ipynb`,
  imported as described below. Without our trained weights, it uses the published ettin-17m.
- The service has no login. The command above opens it only to this computer.
- Without Docker: `uv run uvicorn finrank.api:app`.

**Load test** of the container on an Apple M2 with 8 GB, plugged in. Each user sends the next question as
soon as the last answer arrives:

<!-- api-load:start -->
| Mode | Users | p50 | p95 | Requests per second | Requests measured |
|---|---|---|---|---|---|
| DenseOn | 1 | 57.0 ms | 70.1 ms | 17.3 | 174 |
| DenseOn | 5 | 0.28 s | 0.31 s | 17.6 | 180 |
| DenseOn | 10 | 0.65 s | 0.70 s | 15.4 | 163 |
| DenseOn + reranker | 1 | 0.94 s | 1.25 s | 1.0 | 21 |
| DenseOn + reranker | 5 | 4.84 s | 5.44 s | 1.0 | 25 |
| DenseOn + reranker | 10 | 9.91 s | 10.67 s | 1.0 | 29 |
<!-- api-load:end -->

- Searches run one at a time, because one search already uses several cores. So more users wait longer,
  and the requests per second stay about the same.
- The reranker rows rest on few requests, so their p95 is rough.
- One search is slower in Docker than directly on the Mac (see the v3 table).

## Run the evaluation

Needs an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and `brew install libomp`.

```bash
uv sync
uv run pytest
uv run python scripts/tune_bm25.py
```

The GPU steps are `kaggle/01_encode_corpus.ipynb` and `kaggle/02_rerank.ipynb`. Run them on Kaggle with
"Run All" and import each zip:

```bash
uv run python scripts/import_kaggle.py ~/Downloads/finrank_01_encode_corpus.zip
```

Then `compare_dev.py`, `compare_fusion.py`, `compare_rerankers.py`, `measure_latency.py`,
`choose_systems.py`, `eval_test.py`, `per_query.py` and `build_readme.py` in `scripts/` make the reports,
in this order. [NOTES.md](NOTES.md) explains each step in plain language.
