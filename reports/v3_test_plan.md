# v3 TEST plan

Committed before any TEST question was scored with a v3 model and before any TEST label was loaded for
v3. `scripts/eval_test.py --v3` carries it out, once, on this Mac. This closes v3. There will be no v4.

- **Finalist:** ettin-17m trained with labels + teacher, blended with DenseOn on DenseOn's top 50. The
  weight is the one frozen on DEV: 0.2 for ettin-17m, 0.8 for DenseOn.
- **Three seeds:** as on DEV, the finalist's score for a question is the mean over its three training
  seeds, each blended with the same weight. No seed is picked. The score of each seed is also reported.
- **Compared with:**
  1. DenseOn alone (`runs/denseon_test.trec`, already evaluated in v2)
  2. the published ettin-17m without our training, blended in the same way with its own frozen DEV
     weight: 0.25 for ettin-17m, 0.75 for DenseOn
- **Main question:** does the finalist beat DenseOn alone on nDCG@10?
- **Second question:** did our training help the blended system, on nDCG@10?
- MRR@10 is tested in the same two comparisons. Reranking cannot change Recall@100.
- Paired randomization test, 10,000 resamples, seed 0, Holm over these 4 tests. Significant means an
  adjusted p below 0.05. 95% bootstrap intervals are shown for every difference.
- v2 quality is shown next to it from its own TEST report. It is not tested against the finalist here.
- Weights, depths, models and file checksums are in `v3_final.json`. Nothing else is evaluated, and
  nothing is changed afterwards, whatever the result is.
- **Known weakness:** the published ettin-17m has seen FiQA TRAIN questions. We checked a sample of its
  training data against TRAIN and DEV, but not against TEST. DenseOn may also have seen FiQA.
