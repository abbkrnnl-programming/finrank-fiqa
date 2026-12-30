# v2 TEST plan

Committed before any TEST label was loaded for v2. `scripts/eval_test.py --v2` carries it out, once.

- **Systems:** the two frozen in `v2_final.json`: DenseOn alone, and DenseOn blended with
  Qwen3-Reranker-4B on the top 20 with the frozen weights (0.6 for Qwen, 0.4 for DenseOn). The notebook
  scored the top 50. Ranks 21 to 50 are not used, and no other depth or weight is evaluated.
- **Main question:** does the quality system beat DenseOn alone on nDCG@10?
- **Comparisons:**
  1. quality system against DenseOn: nDCG@10, MRR@10
  2. DenseOn against v1's fast system, bge-small: nDCG@10, MRR@10, Recall@100
  3. quality system against v1's quality system, bge-m3@100: nDCG@10, MRR@10
- Reranking cannot change Recall@100, so it is only tested where the first stage changes.
- Paired randomization test, 10,000 resamples, seed 0, Holm over all 7 tests. Significant means an
  adjusted p below 0.05.
- v1 runs are read from `runs/`. They are not made again.
- The result does not change the choice of systems, whatever it is.
