# v2 selection rule for the first-stage embedder

Committed before `kaggle/03_embedders.ipynb` was run. `choose_embedder` in
`src/finrank/selection.py` applies it.

**Rule:** the model with the highest DEV nDCG@10 among those that

1. beat bge-small significantly on DEV nDCG@10, and
2. have a p95 latency under 500 ms on this Mac's CPU.

If no model passes both, bge-small stays.

Details fixed at the same time:

- Candidates: DenseOn, gte-modernbert-base and Qwen3-Embedding-0.6B, at the revisions and with the
  prompts in `src/finrank/embedders.py`. The prompts come from the model cards. Nothing is tuned.
- Every model reads at most 512 tokens, like bge-small. gte and Qwen3 could read more, so this may
  understate them on long answers.
- Significant means a Holm-adjusted p below 0.05 in the paired randomization test on DEV nDCG@10 over
  500 queries. The correction covers the 3 comparisons with bge-small.
- Latency is the full time for one query (encode and exact search), over the same 50 DEV queries as in
  v1, one at a time, plugged in, with other apps closed. bge-small is measured again in the same session.
- If two models have exactly the same nDCG@10, the one with the lower p95 wins.

**Memorization check.** 1,000 random TRAIN queries (seed 0) are scored too. If a model saw FiQA's training
labels, its lead over bge-small should be larger on TRAIN than on DEV. This check does not enter the rule.
It is reported next to the choice as a warning. It cannot detect everything:

- a model that also saw the DEV questions shows no gap;
- bge-small may have seen FiQA itself, so it is a reference and not a clean control.

**Known before the run.** The model cards publish FiQA TEST scores for these models, and they were visible
when the models were picked. DenseOn's card says that its training mixture was chosen mostly by BEIR
scores, and FiQA is part of BEIR. The rule uses none of those numbers.

**TEST stays locked** until one final v2 system is frozen and committed.
