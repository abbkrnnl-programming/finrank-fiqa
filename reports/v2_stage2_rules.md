# v2 selection rules, stage 2: fusion and reranking

Committed before any fusion of BM25 with DenseOn was scored and before `kaggle/04_rerank_v2.ipynb`
was run. `choose_fast` and `choose_quality` in `src/finrank/selection.py` apply them. DEV only.

## Fast system

**Rule:** DenseOn alone, unless its fusion with tuned BM25 is significantly better on DEV nDCG@10 and
has a p95 latency under 500 ms on this Mac's CPU. Then the fusion.

- Fusion: `alpha * z(DenseOn) + (1 - alpha) * z(BM25)`, z-scores per query over the union of both
  top 100 lists, as in v1. Alpha comes from 0, 0.05, ..., 1.
- Alpha is chosen by 5-fold cross-validation (seed 0, the same folds as the v2 blend). Every query is
  scored with an alpha that was chosen without its fold. Only this held-out score counts.
- Significant means p < 0.05 in the paired randomization test on nDCG@10. It is one comparison, so there
  is no correction. Tests on other metrics are reported but do not decide.
- If the fusion wins, later steps use its held-out ranking, and the alpha to freeze is the best one on
  all of DEV.
- Latency is measured as before: the same 50 queries, one at a time, plugged in, load below 2.5. It is
  only needed if the fusion is significantly better, because DenseOn's p95 is already known.

## Quality system

**Rule:** the system with the highest DEV nDCG@10 among those that are significantly better than the fast
system. If there is none, there is no separate quality system.

- Candidates: Qwen3-Reranker-4B, mxbai-rerank-large-v2 and bge-reranker-v2-m3, each on the fast system's
  top 20 and top 50, each pure and blended. That is 12 systems, or fewer if a model had to be cut to the
  top 20.
- Blend: `w * z(reranker) + (1 - w) * z(fast system)` over the reranked documents, w chosen by the same
  5-fold cross-validation. Only the held-out score counts.
- Significant means a Holm-adjusted p below 0.05 in the paired randomization test on nDCG@10. The
  correction covers all candidates.
- With exactly equal nDCG@10, the smaller depth wins, then the pure reranker.
- No latency limit. The hardware is reported next to the result. Kaggle times are GPU scoring times, not
  latency.

## Known before the run

- bge-reranker-v2-m3 was already scored on DEV in v1, on bge-small's top 100 (`reports/rerank_dev.json`).
- The model cards publish benchmark scores that include BEIR. The rules use none of them.
- DEV has been used for many choices by now, so DEV scores of the chosen systems are optimistic. Only the
  one TEST evaluation at the end gives an honest number.

**TEST stays locked** until one final v2 system is frozen and committed.
