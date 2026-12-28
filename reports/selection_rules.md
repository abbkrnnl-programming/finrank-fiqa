# Selection rules

Committed before any reranker score was looked at. `src/finrank/selection.py` applies them.

**Best quality:** the system with the highest DEV nDCG@10, but only if it beats dense alone
significantly after Holm correction. Otherwise dense alone.

**Best under 500 ms:** the same rule, among systems with a p95 latency under 500 ms on this Mac's CPU.

Details fixed at the same time:

- Systems compared: dense alone (bge-small), and MiniLM and bge-reranker-v2-m3 at depth 20, 50 and 100.
  RRF and convex fusion are not candidates: Task 2A already showed they do not beat dense significantly.
- Significant means a Holm-adjusted p below 0.05 in the paired randomization test on nDCG@10.
  The correction covers all 6 comparisons with dense, for both rules.
- If two systems have exactly the same nDCG@10, the smaller depth wins.
- bge-reranker-v2-m3 is timed on only 10 queries, too few for a p95. It counts as under 500 ms only if
  its slowest query is.
- TEST: RRF, best convex and the chosen systems are compared with dense. The Holm correction covers
  nDCG@10 and MRR@10 for all of them, and Recall@100 for the fusion systems only. Reranking dense's
  top 100 cannot change Recall@100, so there is nothing to test.
