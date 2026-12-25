# Notes

Plain-language log of what was built and why. One section per task.

## 1. Project setup

**What.** The project skeleton: rules in `CLAUDE.md`, dependencies in `pyproject.toml`, and folders for library code (`src/finrank/`), tests, scripts, runs and reports. No retrieval code yet, and the test-qrels guard from rule 2 is still to be written, together with the data loader.

**Why this design.**

- *`src/` layout.* Tests import the installed package, not whatever is in the current folder, so packaging mistakes show up early.
- *Separate `runs/` and `reports/`.* A run file stores the ranking a system produced. Metrics can always be recomputed from it, so every published number can be traced back.
- *Dev for tuning, test once.* If you try many settings and keep the best one on test, the test score is partly luck and is too optimistic. Tuning on dev keeps test an honest estimate.
- *Leakage lesson from fintrust-search.* Labels there came from heuristics that also fed the content features, so a model could score well by relearning the heuristic. Here labels come only from the FiQA qrels (query-document relevance judgements).

**Key formula.** None yet. A TREC run file has one line per retrieved document: `query_id Q0 doc_id rank score system_name`.

**Results.** None yet: nothing has been evaluated.

**Pitfall.** The newest `faiss-cpu` (1.16+) has Apple Silicon wheels only for macOS 15 and later, so installing it failed on macOS 14. We first capped the version, then removed FAISS completely (see section 2). Lesson: a dependency can resolve correctly and still not install on your platform.

**Pitfall.** LightGBM installs from PyPI but fails on `import lightgbm` with `Library not loaded: libomp.dylib`. It uses OpenMP for multithreading, and macOS does not ship that library. The fix is `brew install libomp`. Lesson: "installed" does not mean "works", so import every dependency once after setup.

**Pitfall.** On this Mac, LightGBM, PyTorch and faiss each work alone but crash or hang when used in one Python process. Each loads its own copy of the OpenMP threading library (`libomp`), and the copies conflict. Setting `OMP_NUM_THREADS=1` helped in only one of the four import orders tried. Running each library in its own process worked. Avoid `KMP_DUPLICATE_LIB_OK=TRUE`: it only silences the error, and OpenMP itself warns that results may be wrong.

**Pitfall.** `torch.backends.mps.is_available()` returned `True`, but the GPU operations we tried with PyTorch 2.16 all failed: its GPU code needs a newer macOS than 14. Lesson: test a real operation, not just the availability flag.

## 2. Hybrid setup: Mac + Kaggle

**What.** Light work runs on the Mac's CPU, and GPU work (encoding the corpus, cross-encoder scoring) runs in Kaggle notebooks. `scripts/import_kaggle.py` checks an embeddings zip before anything enters the project. FAISS is removed. The notebooks come with the tasks that need them.

**Why this design.**

- *Exact NumPy search instead of FAISS.* FAISS is most useful for approximate search over very large collections. FiQA is small enough to compare a query with every document, so results are exact and there is no index to tune.
- *One process for LightGBM.* The OpenMP clash disappears if LightGBM never shares a process with PyTorch. Features go through files, which also makes each stage easy to rerun and inspect.
- *Check before import.* A wrong model version, shuffled ids or a half-finished job can produce vectors that look fine but silently ruin results. Re-encoding 50 random documents locally catches most of these.
- *Latency only on the Mac.* Timings from different machines are not comparable.

**Key formula.** Cosine similarity: `cos(a, b) = (a · b) / (|a| |b|)`. For vectors of length 1 this is just the dot product, so searching is one matrix multiplication. `argpartition` finds the top k without sorting everything (about O(N) instead of O(N log N)), and then only those k are sorted.

**Results.** None yet: no real embeddings have been imported.

**Pitfall.** GPU and CPU round floating-point numbers differently, so vectors never match bit for bit. That is why the check is cosine > 0.999 and not exact equality.

## 3. Task 1A: data, metrics, BM25, dense search code

**What.** Data loading with a guard on the test labels, our own metrics and statistics, BM25 tuned on dev, exact dense search, and a Kaggle notebook that encodes the corpus. Dense results come after the notebook has been run.

**The data** (`reports/data_counts.json`). 57,600 documents after dropping 38 empty ones. Train has 5,500 queries, dev 500 and test 648 (1,706 labels). No query appears in two splits. A few labels point to empty documents (35 in train, 2 in dev, 1 in test). We keep them, so no system can find those documents and scores stay slightly conservative.

**BM25.** A keyword scoring formula. A document scores high if it contains the query's words, especially rare ones:

`score(q, d) = sum over query words t of idf(t) * tf / (tf + k1 * (1 - b + b * len(d) / avg_len))`

- `tf` is how often the word occurs in the document, and `idf` is larger for rare words.
- `k1` controls saturation: how quickly extra repetitions stop helping. The 10th "dividend" should add less than the 2nd.
- `b` controls length normalization: 0 ignores length, 1 fully penalizes long documents, which contain more words just by being long.
- Words are stemmed ("dividends" and "dividend" match) and common words are removed. BM25 without stemming would be an unfairly weak baseline.

**nDCG@10.** Measures whether relevant documents are near the top. Each relevant document at rank `i` adds `1 / log2(i + 1)`, so rank 1 counts more than rank 10. The sum is divided by the best possible sum, so 1.0 is a perfect ranking. Recall@100 asks how many relevant documents are in the top 100 at all, which limits any later reranker. MRR@10 looks only at the first relevant document.

**Results on dev** (`reports/bm25_tuning.json`, `runs/bm25_dev.trec`). The best of 80 settings is k1 = 0.9, b = 0.7:

| Metric | Dev | 95% interval |
|---|---|---|
| nDCG@10 | 0.269 | 0.239 to 0.300 |
| Recall@100 | 0.537 | 0.501 to 0.574 |
| MRR@10 | 0.328 | 0.291 to 0.365 |

- The runner-up (k1 = 0.7, b = 0.8) scores 0.2689 against 0.2693. That gap is tiny compared with the interval, so many settings are about equally good. Do not claim that 0.9 / 0.7 is "the" right answer.
- Very low `b` is clearly worse (0.232 for the worst setting), so length normalization matters here.
- Recall@100 means that BM25 misses almost half of the relevant documents. Financial questions and answers often use different words, which is the reason to add dense retrieval.

**Why dev and test are separate.** We picked the best of 80 settings on dev, so its dev score is partly luck and slightly too optimistic. Test queries played no part in that choice, so they give a fair estimate, but only if we look once. `load_qrels("test")` therefore raises an error unless `scripts/eval_test.py` is the running program and makes the call itself. Python cannot stop someone determined; the guard prevents accidents.

**Statistics.**

- *Bootstrap interval:* draw the queries again with replacement 10,000 times and take the middle 95% of the means. It shows how much the score depends on which queries we happened to have.
- *Paired randomization test:* if two systems were equally good, swapping their scores on a query would not matter. Randomly flip the sign of each per-query difference and count how often the mean is at least as large as observed. `p = (count + 1) / (resamples + 1)`.
- *Holm correction:* with many comparisons, some look significant by chance. Sort the p-values and multiply the smallest by m, the next by m - 1, and so on.

**Pitfalls.**

- bge models want a prefix on queries but not on documents. Forgetting it gives no error, only worse results, so a test checks it.
- `argpartition` returns the top k in arbitrary order. They must still be sorted.
- The notebook is self-contained, so it copies settings from the project, and copies can drift apart. A test compares them, and the import rejects a zip made with other settings.
- Interval and test use random numbers. A fixed seed makes them reproducible.
