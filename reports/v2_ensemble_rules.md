# v2 selection rules, stage 2b: ensembles and simplicity

An addition to `v2_stage2_rules.md`, requested after the notebook had run. Committed before any of its
scores were compared with labels: only the import checks had seen them. DEV only.

## More candidates

- The 12 candidates of stage 2 stay: 3 rerankers x top 20 or top 50 x pure or blended with DenseOn.
- New: ensembles of two rerankers (3 combinations) and of all three, always together with DenseOn, on the
  top 20 and top 50. That adds 8, so there are **20 candidates**.
- Score: `w1 * z(reranker 1) + w2 * z(reranker 2) + ... + w0 * z(DenseOn)`, z-scores per query over the
  reranked documents. The weights are 0 or more, sum to 1 and come in steps of 0.05.
- The weights are chosen by the same 5-fold cross-validation (seed 0). Only the held-out score counts.
  With equal means, the first weights in sorted order win.
- Every candidate is tested against DenseOn on nDCG@10 with the paired randomization test. The Holm
  correction covers all 20.

## Simplicity

The stage 2 rule chose the highest nDCG@10 and looked at simplicity only for exact ties. Now:

1. Keep the candidates that are significantly better than DenseOn (Holm-adjusted p below 0.05). If there
   are none, v2 is DenseOn alone.
2. The best of them is the one with the highest nDCG@10.
3. Test every other kept candidate against the best one, with Holm over these tests. Those with an
   adjusted p of 0.05 or more are "not significantly different".
4. Among the best and these, the simplest wins. Simpler means, in this order: fewer rerankers, then the
   smaller depth, then pure before blended. If that is still equal, the higher nDCG@10 wins.

Model size is not part of "simpler". "Not significantly different" does not prove that two systems are
equal. It only means that 500 queries cannot separate them.

If a blend or an ensemble wins, its frozen weights are the best ones on all of DEV.

## Failure overlap (analysis only, decides nothing)

- A system fails on a query if its top 10 holds no relevant document (nDCG@10 is 0).
- Pairs: DenseOn and the three pure rerankers, on the top 20 and on the top 50.
- A failure is fixable if a relevant document is among the reranked documents. Otherwise every system
  fails, which makes overlap look higher than it is. Overlap is reported for all and for fixable failures.
- Overlap = queries where both fail / queries where at least one fails (Jaccard).
- To compare pairs fairly, each pair is also mixed with only its own two scores. Gain = held-out nDCG@10
  of the mix minus that of its better member. With 6 pairs per depth this can only be a hint.

**TEST stays locked** until one final v2 system is frozen and committed.
