# Notes

Plain-language log of what was built and why. One section per task.

## 1. Project setup

**What.** The project skeleton: rules in `CLAUDE.md`, dependencies in `pyproject.toml`, and folders for library code (`src/finrank/`), tests, scripts, runs and reports. No retrieval code yet, and the test-qrels guard from rule 2 is still to be written, together with the data loader.

**Why this design.**

- *`src/` layout.* Tests import the installed package, not whatever is in the current folder, so packaging mistakes show up early.
- *Separate `runs/` and `reports/`.* A run file stores the ranking a system produced. Metrics can always be recomputed from it, so every published number can be traced back.
- *Dev for tuning, test once.* If you try many settings and keep the best one on test, the test score is partly luck and is too optimistic. Tuning on dev keeps test an honest estimate.
- *Lesson from fintrust-search.* Labels there came from a text rule, not from people, so its score measured agreement with the rule. Content features may partly predict that rule; this is a suspicion, not proven (see section 6). Here labels come only from the FiQA qrels (query-document relevance judgements).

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

## 4. Task 1B: dense retrieval results and the first test evaluation

**What.** The Kaggle embeddings passed every import check (57,600 vectors, 50 re-encoded documents matched). We compared bge-small with tuned BM25 on dev, then evaluated three systems, chosen in advance, once on test.

**Dense retrieval.** A neural model turns each text into a vector of 384 numbers, so that texts with similar meaning point in similar directions. The score is the dot product of query and document vectors, which equals cosine similarity because all vectors have length 1. It can match "Is it smart to pay off my house early?" with a text about mortgages that shares no words with it.

**Dev results** (`reports/dev_comparison.json`, 500 queries).

| System | nDCG@10 (95% CI) | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 tuned | 0.269 (0.239 to 0.300) | 0.537 | 0.328 |
| bge-small | 0.409 (0.377 to 0.442) | 0.713 | 0.488 |

The paired randomization test gives p = 0.0003 after Holm correction for all three metrics. Not one of the 10,000 random sign flips gave a difference as large as the real one, so this is the smallest p-value the test can report. BM25 had an advantage here, since it was tuned on these queries, and still lost clearly.

**Test results** (`reports/test_<system>.json`, 648 queries, evaluated once).

| System | nDCG@10 (95% CI) | Recall@100 | MRR@10 | p50 / p95 latency | Index |
|---|---|---|---|---|---|
| BM25 default (k1 = 0.9, b = 0.4) | 0.238 (0.214 to 0.263) | 0.538 | 0.299 | 3.3 / 3.9 ms | 30.5 MB |
| BM25 tuned (k1 = 0.9, b = 0.7) | 0.252 (0.228 to 0.277) | 0.548 | 0.311 | 3.3 / 3.7 ms | 30.5 MB |
| bge-small | 0.403 (0.375 to 0.432) | 0.696 | 0.488 | 10.3 / 11.6 ms | 88.5 MB |

**What the results mean.**

- Meaning-based search beats keyword search clearly on this dataset. The cost is about three times the latency, and a larger index plus a 133 MB model.
- Tuning gave BM25 a small gain on test. The two intervals overlap a lot, and we did not run a paired test for this pair, so do not call the gain significant.
- Tuned BM25 scores lower on test (0.252) than on dev (0.269). That fits picking the best of 80 settings on dev, but the test queries may also simply be harder. bge-small, which was not tuned, also dropped slightly.
- bge-small still misses about 30% of the relevant documents in its top 100. If BM25 finds some of those, combining both can help. That is the next question.

**Harness check.** Before trusting our own numbers, we compare known systems with published test scores (tolerance 0.015):

| System | Ours | Published | Difference |
|---|---|---|---|
| BM25 default | 0.238 | 0.236 | +0.002 |
| bge-small | 0.403 | 0.403 | +0.0005 |

Both pass, so data loading, prefixes, search and metrics very likely work. The BM25 match is weaker evidence: our tokenizer, stopwords and stemmer may differ from the published setup, so small effects could cancel out.

**Key formula.** The p-th percentile latency is the time that p% of queries stay under. p50 is the typical query, p95 the slow ones that users notice. Averages hide slow queries.

**How the test set is protected.** `scripts/eval_test.py` produces all rankings first and loads labels last. It refuses to run with uncommitted code and never evaluates a system that already has a test report.

**Pitfalls.**

- Latency was measured one query at a time after 20 warm-up queries, on an Apple M2 CPU. Batching would look faster but does not reflect a user waiting for one answer. For dense search it includes encoding the query.
- The laptop was on battery with other apps open, so treat the latencies as approximate.
- Index size means different things: BM25 is its saved index with vocabulary, dense is only the vectors. Neither includes the document texts.
- The published scores are a check, not a target. Changing settings to get closer to them would be tuning on test.

## 5. Task 2A: fusion, first stage, and the reranking notebook

**What.** We combined BM25 and bge-small in two ways, compared them on dev, chose the first stage, and wrote a Kaggle notebook that scores its top 100 with two cross-encoders. Reranking results come after the notebook has been run.

**Candidates.** For each query we take the union of both top-100 lists (178 documents on average) and compute both real scores for every document in it. A common shortcut gives a document 0 when one system did not return it. That is wrong: "ranked 101st" is very different from "scored 0".

**Key formulas.**

- *RRF (reciprocal rank fusion):* `score(d) = 1 / (60 + rank_bm25(d)) + 1 / (60 + rank_dense(d))`. It uses only ranks, so the different score scales do not matter and nothing needs tuning. The price: both systems get equal weight, however good they are.
- *Convex fusion:* `score(d) = alpha * z(dense) + (1 - alpha) * z(bm25)` with `z(x) = (x - mean) / standard deviation`, computed per query over the candidates. BM25 scores are unbounded and cosines are at most 1, so they must be brought to one scale first. `alpha` says how much we trust dense search.

**Dev results** (`reports/fusion_dev.json`, 500 queries; p-values against dense alone, Holm-corrected over all 9 tests).

| System | nDCG@10 (95% CI) | p | Recall@100 | p | MRR@10 | p |
|---|---|---|---|---|---|---|
| BM25 tuned | 0.269 (0.239 to 0.300) | 0.0009 | 0.537 | 0.0009 | 0.328 | 0.0009 |
| bge-small (dense) | 0.409 (0.377 to 0.442) | | 0.713 | | 0.488 | |
| RRF, k = 60 | 0.381 (0.349 to 0.414) | 0.049 | 0.700 | 0.21 | 0.462 | 0.21 |
| Convex, alpha = 0.75 | 0.427 (0.394 to 0.460) | 0.053 | 0.719 | 0.41 | 0.510 | 0.12 |

**What the results mean.**

- RRF makes dense search *worse*. BM25 is much weaker here, and equal weight lets its mistakes push good documents down. "Always use RRF" is not a safe rule.
- Convex fusion scores a little higher than dense alone, but this is not significant after correction. Its raw p-value for nDCG@10 is 0.011, and even that is optimistic, because alpha was picked on the same 500 queries. So: fusion did not clearly beat dense.
- The alpha curve (`reports/fusion_alpha_dev.json`) rises until 0.75 and is nearly flat from 0.70 to 0.90, so the exact value does not matter much. At alpha = 0 and 1 it gives exactly the BM25 and dense scores, which is a good check of the code.
- Even the whole union contains only 74.0% of the relevant documents, against 71.3% in dense's top 100. BM25 finds few relevant documents that dense misses.

**Choice of first stage: dense alone.** The rule was written into `scripts/compare_fusion.py` before any fusion score was seen: take the system with the highest Recall@100, but only if it beats dense significantly. A reranker reorders what it gets and cannot add documents, so recall matters most at this stage. Convex gains 0.006 recall with p = 0.41, so the simpler system wins. BM25 is not useless: its score can still become a feature for learning-to-rank.

Dense's top 100 for dev and test were already saved in `runs/bge-small_dev.trec` and `runs/bge-small_test.trec`, so the notebook uses those files. Test labels were not touched.

**Bi-encoder and cross-encoder.** bge-small is a bi-encoder: it encodes query and document separately, so document vectors can be computed in advance and search is fast. A cross-encoder reads query and document *together*, so it can compare their words directly. That is usually more accurate, but nothing can be precomputed. Hence two stages: a fast search over everything, then a slow model on 100 documents.

**The notebook** (`kaggle/02_rerank.ipynb`). 1,148 queries x 100 documents = 114,800 pairs, scored by MiniLM (small and fast) and bge-reranker-v2-m3 (2.3 GB).

- The pairs are packed inside the notebook, so there is nothing to upload.
- No labels: the official `fiqa.zip` contains them, so the notebook downloads a copy that has only documents and queries. Checksums prove the texts are identical to ours.
- It saves raw scores (logits). A sigmoid would squash very good and good documents to almost the same number.
- The import compares ids, shapes and settings, rejects NaN, and re-scores 50 pairs per model on this Mac. The largest allowed difference is 0.01. We use float32 on the GPU, because half precision is faster but less exact.

**Pitfalls.**

- Several documents can have the same BM25 score, above all 0. They share a rank in RRF. Otherwise the document id would decide who is ahead.
- Choosing alpha and testing on the same queries favours fusion. It still did not pass.
- A model's default output may be a sigmoid or a raw score, depending on its config. We set it explicitly.
- Texts longer than 512 tokens are cut, so the end of long answers is not seen.
- The 2.3 GB model download stalled silently halfway. Restarting it over plain HTTPS (`HF_HUB_DISABLE_XET=1`) worked. Checking the bytes on disk showed the stall; the progress bar did not.
- The notebook was rehearsed on the Mac's CPU with 40 pairs per model, including an interruption, a resume and the import checks. The GPU itself is only tested by the 100-item check on Kaggle.

## 6. Task 2B: rerankers, the final choice, and the README

**What.** We imported the Kaggle scores (largest difference on 50 re-scored pairs per model: 0.000006), compared both rerankers with dense on dev, measured latency, chose the final systems by rules written beforehand, and evaluated them once on test.

**Why write the rules first.** After seeing scores it is easy to invent a reason for the favourite. `reports/selection_rules.md` was committed before any reranker score was opened, so the choice cannot follow from the results by accident.

**Dev results** (`reports/rerank_dev.json`, `reports/latency.json`). p is Holm-corrected over the 6 comparisons with dense. Latency is the full time for one query on the M2 CPU, plugged in.

| System | nDCG@10 | p | Median latency |
|---|---|---|---|
| Dense alone | 0.409 | | 10.9 ms |
| MiniLM, top 20 / 50 / 100 | 0.399 / 0.390 / 0.383 | 0.24 / 0.084 / 0.024 | 0.31 / 0.59 / 1.18 s |
| bge-reranker-v2-m3, top 20 / 50 / 100 | 0.452 / 0.455 / 0.455 | 0.0006 each | 5.09 / 10.44 / 22.04 s |

- *Best quality:* bge-reranker-v2-m3 on the top 100. It wins over depth 20 by only 0.003, for about four times the latency. The rule looks at quality only; for a real product, depth 20 would be the better deal.
- *Best under 500 ms:* dense alone. MiniLM on 20 documents is fast enough but scores below dense.
- A reranker is not automatically an improvement. MiniLM gets worse the more documents it may reorder: every extra document is another chance to push a good one down.

**Test results** (`reports/test_comparison.json`, 648 queries, difference to dense alone at 0.403 nDCG@10 and 0.488 MRR@10).

| System | nDCG@10 | p (Holm) | MRR@10 | p (Holm) |
|---|---|---|---|---|
| RRF | 0.376 | 0.008, worse | 0.445 | 0.002, worse |
| Convex, alpha = 0.75 | 0.421 | 0.008, better | 0.503 | 0.156, not significant |
| bge-reranker-v2-m3, top 100 | 0.430 | 0.020, better | 0.517 | 0.090, not significant |

- The reranker's gain shrank from 0.046 on dev to 0.027 on test. It is real on nDCG@10, but smaller than dev suggested. Picking the best of several systems on dev always favours the winner a little.
- Convex fusion just missed significance on dev (p = 0.053) and passed on test. Dev and test are two samples; a result near the limit can fall on either side. "Not significant" never meant "no effect". We keep the choice, because switching now would mean choosing on test. A next version could test convex fusion as the first stage on dev.
- Recall@100 did not change significantly for any fusion. For the reranker it is identical to dense by construction, so it is not tested.

**Key formula.** Reranking at depth k: sort the first k documents by reranker score and leave the rest in dense order. `latency = encode + search + k x time per pair`. Search takes milliseconds, so the reranker decides almost everything.

**Wins and losses** (`reports/per_query.md`, dev). The reranker is better on 172 queries, worse on 115 and equal on 213. An average gain hides many losses. It scores 0 on 136 queries, and for 73 of them no labelled answer was in dense's top 100, so no reranker could help. This report uses dev, because reading single test failures and then improving the system would turn test into a second dev set.

**fintrust-search, facts and suspicion.**

- *Facts:* a text rule made the labels (first query word, any other query word, at least 20 words). nDCG@10 rose from 0.072 to 0.227, mostly from content features. Social (p = 0.69) and graph features (p = 0.35) gave no significant nDCG@10 gain.
- *Suspicion, not proven:* content features may partly predict the rule, because both read the same text.
- *Conclusion:* the score measured agreement with the rule, not real relevance. In an interview, say exactly that, and do not say "leakage" as if it had been shown.

**Pitfalls.**

- `eval_test.py` crashed while saving the comparison, because numpy numbers cannot be written as JSON. All rankings and scores had been saved before, so the restart only compared them; the test rankings are byte for byte the same. The unit test had not tried to save its result. Now it does.
- Ten queries are too few for a p95: it would be almost the slowest query. We report the maximum and say so.
- Latency on battery or with other apps open is not reliable. `scripts/measure_latency.py` refuses to run on battery.
- FiQA has a licence conflict: its organisers allow non-commercial use only, but the BEIR copy says CC BY-SA 4.0.

## 7. Judging the worst failures

**What.** One person read the ten worst dev failures of the final reranker and gave each a verdict: 4 missing label, 3 real mistake, 3 unclear. The verdicts are in `reports/failure_notes.json`, and `scripts/per_query.py` puts them into `reports/per_query.md`.

**Why.** nDCG@10 only says that no labelled answer is in the top 10. It cannot say whether the results are bad or the labels are incomplete. Only reading them can.

**What it means.**

- *Missing label:* a top result answers the question, but nobody labelled it, so it counts as wrong.
- *Real mistake:* the results share the topic or words of the question, but do not answer it.
- *Unclear:* the question leaves out something the labelled answer depends on.
- These are the ten worst cases, judged by one person. Do not say "40% of the labels are missing": that would need a random sample and more than one judge.

**Pitfalls.**

- Notes typed into a generated file are lost when it is generated again. That is why they have their own file.
- The report quotes at most 25 words per document, because the licence of the dataset is unclear.

## 8. v2, part 1: diagnosis, blending, and the embedder notebook

**What.** On the branch `v2`, using DEV and TRAIN only: we measured where nDCG@10 is lost, blended reranker and dense scores with cross-validated weights, fixed the rule for a new embedder, and wrote `kaggle/03_embedders.ipynb`. The embedder results come after the notebook has been run.

**Diagnosis** (`reports/v2_diagnosis.md`). Lost nDCG@10 is `1 - nDCG@10`. We split it by comparing three rankings of the same query: the top 100 in perfect order, the top 10 in perfect order, and the real one.

- Dense loses 0.591 in total: 0.252 because the answer is not in the top 100, 0.228 because it is in the top 100 but not the top 10, and 0.111 from order inside the top 10.
- The reranker can only fix the last two. A perfect one would stop at 0.748. So the first stage is the largest single problem, and that is why v2 looks for a better embedder.
- The reranker moves 136 labelled answers into the top 10 but also pushes 80 out. That is why blending is worth a try.
- When question and labelled answer share few words, both systems do badly (about 0.20) and the reranker adds almost nothing.

**Blend.** `score = w * z(reranker) + (1 - w) * z(dense)`, with z-scores per query over the reranked documents. `w = 0` is dense alone and `w = 1` is the pure reranker.

**Why cross-validation.** Choosing the best weight on 500 queries and reporting the score on the same 500 is too optimistic. Instead we split DEV into 5 folds. The weight for one fold is chosen on the other four, so every query is scored with a weight that never saw it. That is the held-out score.

**Blend results** (`reports/blend_dev.json`, DEV nDCG@10, held out; dense alone is 0.409; p-values Holm-corrected over all 12 tests).

| Reranker | Blend (95% CI) | Pure reranker | p vs dense | p vs pure | Weights over folds |
|---|---|---|---|---|---|
| minilm@20 | 0.423 (0.390 to 0.456) | 0.399 | 0.008 | 0.002 | 0.35 to 0.6 |
| minilm@50 | 0.427 (0.394 to 0.460) | 0.390 | 0.005 | 0.001 | 0.4 to 0.55 |
| minilm@100 | 0.427 (0.394 to 0.460) | 0.383 | 0.004 | 0.001 | 0.4 to 0.55 |
| bge-m3@20 | 0.457 (0.424 to 0.490) | 0.452 | 0.001 | 0.250 | 0.75 to 0.8 |
| bge-m3@50 | 0.465 (0.432 to 0.498) | 0.455 | 0.001 | 0.055 | 0.75 to 0.85 |
| bge-m3@100 | 0.469 (0.436 to 0.502) | 0.455 | 0.001 | 0.019 | 0.75 to 0.85 |

- All six blends beat dense significantly.
- MiniLM alone scored below dense at every depth. Blended, it scores above. It knows something dense does not, but it should not decide alone.
- For bge-m3 the blend beats the pure reranker significantly only at depth 100. At 20 and 50 the gain is not significant.
- The strong reranker gets a high weight and the weak one about half. The weights hardly change between folds, so they are stable.
- The blend adds almost no time to reranking, but bge-m3 still needs seconds per query (section 6). Nothing has been chosen from this table yet.

**The embedder rule** (`reports/v2_selection_rules.md`), committed before the notebook was run: highest DEV nDCG@10 among the models that beat bge-small significantly and have a p95 under 500 ms on this Mac. If none passes, bge-small stays.

**Memorization check.** Public models may have been trained on FiQA's TRAIN labels. Then they would look better on TRAIN than they are on new questions. We compare each model's lead over bge-small on 1,000 TRAIN queries with its lead on DEV: `excess = lead(TRAIN) - lead(DEV)`. Using the lead and not the raw score matters, because TRAIN questions may simply be easier. The check has blind spots: a model that also saw the DEV questions shows no gap, and bge-small may have seen FiQA itself.

**Pitfalls.**

- Every model wants different prompts: DenseOn `query: ` and `document: `, Qwen3 an instruction before the query, gte none. A wrong prompt gives no error, only worse results. The notebook stops if our prompt differs from the one saved with the model.
- gte and Qwen3 are stored in half precision. We load them in float32, so that Kaggle and this Mac give the same vectors.
- All models read at most 512 tokens, for a fair comparison with bge-small. gte and Qwen3 could read more.
- The model cards list FiQA TEST scores. We saw them, but the rule does not use them.
- Held-out scores of different folds are not fully independent, because their training folds overlap. The p-values are therefore approximate.
- The notebook was rehearsed on this Mac with 100 documents and 40 queries, including an interruption, a resume and the import checks. The GPU itself is only tested by the 100-item check on Kaggle.

## 9. v2, part 2: choosing the embedder

**What.** The vectors from Kaggle passed every import check. We measured latency on this Mac, compared the three models with bge-small on DEV, and applied the rule committed before the notebook was run. TEST was not used.

**DEV results** (`reports/v2_embedders.json`, 500 queries; p against bge-small on nDCG@10, Holm-corrected over 3; latency from `reports/v2_embedder_latency.json`).

| Model | nDCG@10 (95% CI) | p | Recall@100 | MRR@10 | p50 / p95 |
|---|---|---|---|---|---|
| bge-small | 0.409 (0.377 to 0.442) |  | 0.713 | 0.488 | 11 / 16 ms |
| denseon | 0.569 (0.537 to 0.601) | 0.0003 | 0.885 | 0.648 | 33 / 35 ms |
| gte-modernbert | 0.506 (0.472 to 0.539) | 0.0003 | 0.811 | 0.589 | 31 / 33 ms |
| qwen3-0.6b | 0.423 (0.391 to 0.456) | 0.18 | 0.755 | 0.487 | 155 / 171 ms |

**Choice: DenseOn.** It has the highest score, beats bge-small significantly and is far below 500 ms. gte-modernbert also passes, but scores lower. Qwen3 is the largest model, and it is not significantly better than bge-small here. Bigger is not automatically better.

- DenseOn alone scores higher on DEV than the best blend of bge-small and the large reranker (0.469, section 8), in milliseconds instead of seconds. We did not run a paired test for that pair.
- Its Recall@100 is much higher than bge-small's. The diagnosis said that the first stage loses the most, and this is where the gain is.

**Memorization check** (nDCG@10; lead means the difference to bge-small).

| Model | TRAIN (1,000) | DEV (500) | Lead TRAIN / DEV | Excess (95% CI) |
|---|---|---|---|---|
| bge-small | 0.430 | 0.409 |  |  |
| denseon | 0.584 | 0.569 | +0.155 / +0.160 | -0.005 (-0.033 to +0.023) |
| gte-modernbert | 0.502 | 0.506 | +0.072 / +0.096 | -0.024 (-0.052 to +0.003) |
| qwen3-0.6b | 0.432 | 0.423 | +0.002 / +0.014 | -0.012 (-0.037 to +0.014) |

`excess = lead(TRAIN) - lead(DEV)`. If a model had learned FiQA's TRAIN labels, the excess should be clearly positive. All three intervals contain 0, so there is no sign of that.

**What this does not prove.** A model that saw the whole dataset, DEV and TEST included, would also show no gap. FiQA's texts come from public forum posts, which are common in training data. DenseOn's training mixture was explored mostly with BEIR scores, and its final training data is not public. bge-small may have seen such data too. In an interview, say "no sign of TRAIN label memorization", not "the model is clean".

**Pitfalls.**

- Plugging the Mac in started a photo sync. The first latency run happened at a load of 12, and Qwen3's p95 was 604 ms, above the limit. Before looking at any quality score we decided to repeat it once below a load of 2.5 and to use that result. Qwen3's p95 was then 171 ms. Both files are kept (`reports/v2_embedder_latency_busy.json`). It did not matter in the end, because Qwen3 failed the significance rule anyway.
- "Plugged in" is not the same as "idle". Check the load as well.

## 10. v2, part 3: fusion with BM25, a new diagnosis, and the reranking notebook

**What.** Still DEV only. We committed the rules for the two v2 systems first (`reports/v2_stage2_rules.md`), then tested whether BM25 helps DenseOn, looked again at where nDCG@10 is lost, and wrote `kaggle/04_rerank_v2.ipynb`. The reranker results come after the notebook has been run.

**The rules in short.**

- Fast system: DenseOn alone, unless its fusion with BM25 is significantly better on nDCG@10 and has a p95 under 500 ms.
- Quality system: the best reranked or blended system, only if it is significantly better than the fast one after Holm correction over all candidates. No latency limit.

**Fusion** (`reports/v2_fusion.json`). `score = alpha * z(DenseOn) + (1 - alpha) * z(BM25)`, alpha by 5-fold cross-validation, held-out scores.

| System | nDCG@10 (95% CI) | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 tuned | 0.269 (0.239 to 0.300) | 0.537 | 0.328 |
| DenseOn | 0.569 (0.537 to 0.600) | 0.885 | 0.648 |
| DenseOn + BM25 | 0.574 (0.541 to 0.605) | 0.886 | 0.654 |

- Fusion against DenseOn on nDCG@10: p = 0.13. That is not significant, so the rule keeps **DenseOn alone as the fast system**.
- Every fold chose alpha = 0.95, so BM25 gets only 5% of the weight. A strong embedder leaves little for keyword search to add here.
- "Not significant" does not mean "no effect". It means that 500 queries cannot tell this small difference from chance. The simpler system wins in that case.
- The fusion's latency was not measured, because it could not change the choice any more.

**Diagnosis of the fast system** (`reports/v2_diagnosis_fast.md`).

| Lost nDCG@10 | bge-small | DenseOn |
|---|---|---|
| Not in top 100 | 0.252 | 0.096 |
| In top 100 but not top 10 | 0.228 | 0.213 |
| In top 10 but imperfect | 0.111 | 0.122 |
| Total | 0.591 | 0.431 |

- The new embedder fixed mostly the first part: answers that were never found. The other two parts hardly changed.
- So the largest problem has moved from finding to ordering, and ordering is what a reranker does. That is why reranking is the right next step now.
- A perfect reranker would reach 0.843 on DenseOn's top 50 and 0.764 on its top 20. This is a ceiling, not a forecast.
- Questions that share few words with their answer are still the hardest group (0.363).

**The notebook.** It scores DenseOn's top 50 for the 500 DEV queries (25,000 pairs) with Qwen3-Reranker-4B, mxbai-rerank-large-v2 and bge-reranker-v2-m3. Each GPU holds one copy of the model and scores every second pair.

**How a language model reranks.** Qwen3 and mxbai are language models. The prompt shows the question and the document and asks for a judgment: "yes" or "no" for Qwen3, "1" or "0" for mxbai. We read how strongly the model prefers one next word over the other: `score = logit(yes) - logit(no)`. No text is generated. bge is a classic cross-encoder that outputs one number.

**What is checked before the long work.**

- The prompt is compared with the text from the model card, and the card's own example must get about the card's scores.
- 100 random pairs per model: no NaN, a good answer beats a bad one, and float16 agrees with float32.
- The longest texts must fit in memory.
- The time for all pairs is estimated. A model that needs more than 5 hours is cut to the top 20, and that is recorded.

**What this Mac can check** (8 GB RAM).

| Model | Check here | Check on Kaggle |
|---|---|---|
| bge-reranker-v2-m3 | 50 pairs in float32 | float16 against float32 |
| mxbai-rerank-large-v2 | 10 pairs in float16 | float16 against float32 |
| Qwen3-Reranker-4B | none, it does not fit | float16 against float32, split over both GPUs |

So Qwen's scores have no independent check on a second machine. This is weaker than for the other models, and we say so.

**Why float16 needs its own limit.** The old import limit (0.01) was for float32 against float32. float16 keeps only about three digits, so scores move a little. On this Mac, 50 bge pairs moved by at most 0.006. For larger models we expect more, so the limit is 0.5 with a correlation above 0.999. It was fixed before any Kaggle score was seen.

**Pitfalls.**

- Cutting a finished prompt at a maximum length can remove the instruction at its end, because the document comes before it. We cut the document to 1,024 tokens first and then build the prompt. Only 0.8% (Qwen3, mxbai) to 1.0% (bge) of the pairs are cut.
- float16 can overflow on a rare text. Such pairs are scored again in float32 and counted, so hours of work are not lost.
- A check that stops the notebook is useful before the long work and harmful after it. The last comparison is therefore only recorded, and the import decides.
- The rehearsal on this Mac used the small Qwen3-Reranker-0.6B in place of the 4B model, with a forced overflow, an interruption and the cut to a smaller depth. The two GPUs, the 4B model's memory use and its speed are only tested on Kaggle.
- bge-reranker-v2-m3 is scored in float16 here and with longer documents than in v1, so its scores are not identical to v1.

## 11. v2, part 4: rerankers, ensembles and the frozen system

**What.** The Kaggle scores passed every import check. We compared 20 candidates on DEV, looked at which systems fail together, froze the final v2 system and prepared the notebook that scores the TEST queries. No TEST labels were loaded.

**Rules first.** Ensembles and the preference for simpler systems were new, so they were written down in `reports/v2_ensemble_rules.md` and committed before any of these scores met a label.

**How an ensemble works.** `score = w1 * z(reranker 1) + ... + w0 * z(DenseOn)`. The z-score puts all models on one scale within a query: `z = (score - mean) / standard deviation`. The weights sum to 1. They are chosen on four fifths of the queries and used on the last fifth, so no query helps to choose its own weights.

**Results** (`reports/v2_rerankers.md` has all 20; p against DenseOn, Holm over 20).

| System | nDCG@10 (95% CI) | p |
|---|---|---|
| DenseOn alone | 0.569 (0.537 to 0.600) | |
| Qwen3-Reranker-4B alone, top 20 | 0.561 (0.529 to 0.592) | 0.79 |
| mxbai alone, top 20 | 0.567 (0.534 to 0.599) | 0.82 |
| bge alone, top 20 | 0.514 (0.482 to 0.545) | 0.002, worse |
| **DenseOn + Qwen, top 20** | 0.602 (0.570 to 0.633) | 0.002 |
| DenseOn + Qwen, top 50 | 0.605 (0.573 to 0.636) | 0.002 |
| DenseOn + all three, top 20 | 0.599 (0.567 to 0.631) | 0.002 |

- **No reranker alone beats DenseOn.** The same bge reranker helped bge-small in v1 and hurts here. A reranker is only useful compared with the first stage it gets.
- **Blending does help.** DenseOn and Qwen make different mistakes, so their average is better than each of them.
- **More models did not help.** The weights show why: bge gets 0 next to Qwen, and mxbai gets only 0.05 to 0.10 on all of DEV. Its weight also jumps between folds (0 to 0.45), so it is not stable. More weights also mean more to learn from the same 400 queries.
- p = 0.002 is the smallest value possible here: 10,000 random swaps give at least 0.0001, times 20 candidates.

**The choice.** The best score is DenseOn + Qwen on the top 50 (0.605). The top 20 version scores 0.602, and the difference is not significant (p = 0.69). By the rule the simpler one wins: one reranker, 20 documents, `0.6 * z(Qwen) + 0.4 * z(DenseOn)`. It is frozen in `reports/v2_final.json`.

- Model size was not part of "simpler". DenseOn + mxbai on the top 20 is not significantly different from the best system either (p = 0.33), and mxbai is a smaller model. With a cost limit it would be a reasonable choice.

**Do systems fail on the same queries?** A failure means no relevant document in the top 10. Overlap = queries where both fail / queries where at least one fails.

- On the top 20 every pair overlaps by 0.70 to 0.77. But for 66 of 500 queries the top 20 holds no relevant document at all, so everybody fails there. Without them the overlap falls to between 0.21 and 0.39.
- DenseOn + Qwen has the lowest fixable overlap (0.21) and the largest gain from mixing (+0.033).
- Is lower overlap linked to a better mix? Weakly. The rank correlation between fixable overlap and gain is -0.60 on the top 20 and -0.54 on the top 50. With only 6 pairs each, that is a hint and not evidence. With all failures counted, the correlation is about 0.
- Low overlap is not enough. Qwen + bge also overlaps little (0.24), but gains only +0.007, because bge is weaker. A good partner makes different mistakes **and** is good itself.

**The TEST notebook** (`kaggle/05_rerank_test.ipynb`). DenseOn ranked the 648 TEST queries on this Mac, without labels. The notebook scores the top 50 with Qwen only. The frozen system uses only the top 20 of them; the other 30 must not lead to a new choice.

**Pitfalls.**

- A clean-up that deletes a folder fails when it is run a second time. It now checks first whether the folder is there, and a test runs the last cell twice.
- DEV has now been used for many choices, so 0.602 is probably a little too high. Only the TEST evaluation gives an honest number.
- Qwen3-Reranker-4B has no independent check on this Mac, because it does not fit. Kaggle compared float16 with float32 instead: the largest difference was 0.03.
- The TEST notebook was rehearsed here with a fake model, including the import. The real model is only tested by the 100-pair check on Kaggle.

## 12. v2, part 5: the TEST evaluation

**What.** The TEST scores from Kaggle passed the import checks. We wrote down seven comparisons in `reports/v2_test_plan.md`, committed them together with the evaluation code, and then ran `scripts/eval_test.py --v2` once.

**Results** (`reports/test_denseon.json`, `reports/test_qwen+denseon@20.json`, 648 queries).

| System | nDCG@10 (95% CI) | MRR@10 | Recall@100 |
|---|---|---|---|
| v1 fast: bge-small | 0.403 (0.375 to 0.432) | 0.488 | 0.696 |
| v1 quality: bge-m3@100 | 0.430 (0.402 to 0.458) | 0.517 | 0.696 |
| v2 fast: DenseOn | 0.539 (0.511 to 0.566) | 0.618 | 0.860 |
| **v2 quality: DenseOn + Qwen, top 20** | 0.581 (0.554 to 0.608) | 0.656 | 0.860 |

**Comparisons** (`reports/v2_test_comparison.json`, nDCG@10).

| Comparison | Difference | Wins / losses |
|---|---|---|
| v2 quality against v2 fast | +0.042 | 222 / 103 |
| v2 fast against v1 fast | +0.135 | 339 / 81 |
| v2 quality against v1 quality | +0.151 | 356 / 60 |

All seven tests are significant, with an adjusted p of 0.0007. That is the smallest value possible: 10,000 random swaps give at least 0.0001, times 7 tests.

**What the results mean.**

- The main question has a clear answer: blending Qwen with DenseOn helps on unseen queries too. The gain on TEST (+0.042) is even a little larger than on DEV (+0.033), so it was not an accident of choosing on DEV.
- Both v2 systems score lower on TEST than on DEV (DenseOn 0.569 to 0.539, quality 0.602 to 0.581). DEV and TEST hold different queries, and DEV was used for choosing. We cannot separate the two reasons. bge-small also fell a little (0.409 to 0.403).
- Most of the progress since v1 comes from the better embedder. It finds more of the answers (Recall@100 0.696 to 0.860), and a reranker can only order what was found.

**What this does not prove.** DenseOn may have seen FiQA during training, and we did not check Qwen3-Reranker-4B at all. The order of the systems on this dataset is clear. How large the gain would be on new financial questions is not known.

**In an interview.** "I chose everything on DEV by rules written beforehand, froze the system, committed the TEST plan and evaluated once. The reranker blend gained 0.042 nDCG@10. The large jump from v1 comes with a caveat about training data."

**Pitfalls.**

- The notebook scored 50 documents per query, but the frozen system uses 20. Trying 50 on TEST "just to see" would be choosing on TEST, so the script cannot do it.
- Before loading labels we checked that the evaluation formula gives exactly the same DEV rankings as before.

## 13. v2, part 6: error analysis on DEV

**What.** `scripts/analyse_errors_v2.py` lists 20 DEV queries where the frozen quality system does badly: the 10 that reranking hurt most, and the 10 lowest scores among queries with a labelled document in DenseOn's top 20. For each it shows the question, the top 5 before and after, the labelled documents, all ranks and both models' scores. The system was not changed and TEST was not used.

- `reports/v2_errors.md` has excerpts of at most 15 words, `reports/v2_errors.json` has the numbers.
- `artifacts/v2_errors_full.md` has the full texts. It is not in git, because the dataset's licence is unclear.
- `reports/v2_error_verdicts.json` holds one empty verdict per query. A person fills it in. Running the script again copies the verdicts into both reports and never changes them.

**Why this design.**

- The verdicts are empty on purpose. A suggested answer would influence the person who judges.
- The rules for ties are fixed in the code, because many queries have the same score. In the first list, `3802` and `1653` are just as bad as the tenth query and are left out only by the tie rule.
- A query is in one list only. The first list is filled first.

**Key formula.** A perfect reranker puts the labelled documents of the top 20 first, and nDCG@10 is computed as usual. Labelled documents outside the top 20 stay missing, so the result is below 1.

| DEV, 500 queries | nDCG@10 |
|---|---|
| DenseOn | 0.569 |
| Final system | 0.602 |
| Perfect reranker of DenseOn's top 20 | 0.764 |

**What the results mean.**

- With 20 documents per query, no reranker can score above 0.764 on DEV. The final system has gained 0.033 of the 0.195 that is possible above DenseOn, about 17%.
- Reranking made 160 queries better, 72 worse and left 268 the same. For 66 queries the top 20 holds no labelled document.
- The ceiling counts labels only. If good answers have no label, both the scores and the ceiling are affected, so the gap is not simply "the reranker's mistakes".

**Pitfalls.**

- The 20 queries were picked because they went badly. The share of each verdict among them is not a rate for the dataset.
- Raw scores of the two models cannot be compared with each other: DenseOn gives a similarity, Qwen a logit. The z-scores in brackets are what the system adds up.
- If these errors lead to a new system, it needs new rules on DEV and its own single TEST evaluation.

## 14. v3, part 1: the plan

**What.** `reports/v3_plan.md` plans a small reranker that learns from FiQA's TRAIN labels and from the v2 quality system. Nothing is trained yet. `src/finrank/train_student.py` has the training loop as a function with a docstring but without a body, and `tests/test_train_student.py` describes what it must do.

**Why this design.**

- This is called distillation: a large teacher scores many documents, and a small student learns to give the same order. The teacher says something about every document, but a label exists for only 2.6 documents per question.
- An unlabelled document is not automatically wrong. If the teacher likes it, it is not used as a negative.
- The loop does not know the loss. It gets `score`, `loss` and `evaluate` as functions, so it can be tested on a toy model in two seconds.
- 500 TRAIN questions are held out for all choices. DEV is used only once, at the end.

**Key formula.** Teacher loss: KL(softmax(teacher scores) || softmax(student scores)) over the documents of one question. Only the order and the distances within a question count, not the level of the scores.

**What the numbers mean.** On this Mac, ettin-17m reranks 20 documents in 141 ms and MiniLM in 297 ms (`reports/v3_student_latency.json`, median of 20 questions). bge-reranker-v2-m3 needed about 5 seconds in v1.

**Pitfalls.**

- Always read what a "ready" model was trained on. The Ettin rerankers have seen FiQA TRAIN, so "untrained" is not really untrained for them.
- The first latency run overlapped with tests on the same Mac and was thrown away.
- Tests for code that does not exist yet are marked `xfail` for `NotImplementedError` only. A wrong result still fails.

## 15. v3, part 2: TRAIN against DEV, and the teacher notebook

**What.** The plan is approved, with rules for blending the student and for the share of the teacher's gain that it keeps. DenseOn ranked all 5,500 TRAIN questions. `kaggle/06_teacher_train.ipynb` scores 141,698 TRAIN pairs with Qwen3-Reranker-4B.

**Why compare TRAIN and DEV first?** If the first stage had learned TRAIN by heart, the student would train on lists that are too easy, and the DenseOn part of the teacher would look better than it is.

**Results** (`reports/v3_train_dev.json`). DenseOn has nDCG@10 0.561 on TRAIN and 0.569 on DEV. The labelled documents have a median rank of 6 on both. TRAIN is not easier, so nothing has to be corrected. BM25 is the control, because it has not learned from any text: DenseOn's lead over it is 0.311 on TRAIN and 0.300 on DEV, and the difference may be chance (95% interval -0.019 to +0.041).

**Key formula.** Share kept = (student - DenseOn) / (teacher - DenseOn). It is a ratio of two uncertain numbers, so its interval is computed by resampling the questions, with the same questions for all three systems.

**Pitfalls.**

- The lists in the notebook have different lengths, because labelled documents were added. The scores are therefore saved as one long row, and the import puts them back by position. A test checks that a shuffled row is rejected.
- The lists are sorted by document id. Otherwise the added documents at the end would show the labels.
- The notebook was rehearsed on this Mac with a fake model: a crash in the middle, a restart from the checkpoints, the last cell twice, and the import. The real model is only tested by the 100-pair check on Kaggle.

## 16. v3, part 3: the teacher scores on TRAIN

**What.** The Kaggle scores are imported: 141,698 TRAIN pairs scored by Qwen3-Reranker-4B, in 3.7 hours. `scripts/analyse_teacher.py` compares labelled with unlabelled documents, counts what each filter threshold would remove, and checks the plan's stopping rule. Nothing is trained yet. All numbers are in `reports/v3_teacher_scores.json`.

**Import.** All checks passed: the same pairs, the same settings, no missing values. On 100 pairs, float16 and float32 differ by at most 0.026 (limit 0.5). Qwen does not fit on this Mac, so its scores are checked only on Kaggle.

**Labelled against unlabelled** (Qwen's raw score, above 0 means "more yes than no").

| Documents | Count | 25th percentile | Median | 75th percentile | Above 0 |
|---|---|---|---|---|---|
| labelled, all | 14,131 | 0.28 | 3.15 | 5.24 | 77% |
| labelled, in the top 20 | 9,817 | 2.48 | 4.27 | 5.99 | 92% |
| labelled, rank 21 or lower | 4,314 | -3.42 | -0.80 | 1.65 | 41% |
| unlabelled, all | 127,567 | -3.21 | -0.41 | 2.16 | 46% |
| unlabelled, in the top 20 | 100,183 | -2.41 | 0.30 | 2.60 | 53% |
| unlabelled, random from ranks 21-100 | 27,384 | -5.38 | -2.87 | -0.39 | 22% |

Key number: take one random labelled and one random unlabelled document from the top 20. The labelled one has the higher score in 83% of cases. 50% would be guessing, 100% a perfect separation. The groups are different but overlap a lot. The scores alone cannot say whether a high unlabelled document is a missing label or a mistake of Qwen.

**The filter.** The thresholds come from 1,286 labelled documents of the 500 held-out questions. The counts are for the 5,000 training questions, which have 115,971 scored unlabelled documents.

| Percentile | Threshold | Removed | Removed in the top 20 | Negatives left per question (median) | Questions with fewer than 5 / none |
|---|---|---|---|---|---|
| 10 | -2.70 | 82,284 (71%) | 77% | 5 | 2,275 / 422 |
| 25 | 0.48 | 48,101 (41%) | 48% | 14 | 394 / 9 |
| 50 | 3.29 | 16,838 (15%) | 18% | 21 | 11 / 0 |
| 75 | 5.40 | 3,405 (3%) | 4% | 23 | 0 / 0 |

"Removed" means: not used as a negative. The document stays in the teacher part of the loss. The low thresholds remove mostly the hard negatives from the top 20, so the student would learn from easier ones. The 10th percentile leaves 422 questions without any negative, so for them the labels-only loss has nothing to compare with. The thresholds are not changed because of this: the plan fixed them, and stage 2 chooses.

**Stopping rule: passed.** On the held-out questions the teacher (blend) has nDCG@10 0.594 and DenseOn 0.576. The gain is 0.018 (95% interval 0.007 to 0.030, adjusted p = 0.005). Qwen alone has 0.566 and is not significantly different from DenseOn, but significantly worse than the blend. The gain that the student can copy is small, so its own gain will be hard to prove.

**TRAIN against DEV.** In the top 20, labelled documents have a median score of 4.45 on the held-out questions and 4.40 on DEV. The chance that a labelled one is higher is 84% on both. There is no sign that Qwen has learned TRAIN by heart.

**The highest unlabelled documents.** `artifacts/v3_high_unlabelled.md` (not in git) holds the 10 with the highest scores, for reading by eye. All 10 are in DenseOn's top 6, and none is a copy of a labelled document of its question.

**Pitfalls.**

- The filter uses Qwen's raw score, not the blend. A z-score has mean 0 for every question, so it cannot be compared between questions.
- Many labelled documents lie outside the top 20 and score low. They pull the thresholds down, so the low thresholds remove more than one would expect.
- The 10 highest documents are the extreme end. If all 10 are good answers, this does not mean that most of the removed ones are.

## 17. v3, part 4: a smaller plan, the finished loop, and the training notebook

**What.** The scope of v3 was reduced before any training (`reports/v3_plan.md`). `train()` is finished, and `kaggle/07_train_students.py` trains and scores all students in one notebook. Nothing is trained yet.

**What was changed in `train()`.**

- **Import.** `torch` was imported only for the type checker, so the function failed at the first `torch.` call. Now it is a normal import.
- **Learning rate.** It is set before every update: it rises for the first 10% of the steps and then falls in a straight line. Large first steps could destroy what the published model already knows. Small last steps let it settle.
- **Mixed precision.** The forward pass runs in float16, which is faster on a GPU. Very small gradients would become 0 in float16, so the scaler multiplies the loss by a large number first and divides the gradients afterwards. The gradients must be divided back **before** clipping, otherwise the limit of 1.0 would cut numbers that are thousands of times too large.
- **Last step.** `step == total_steps` was already right and stayed as it was.

**Key formulas**, for the scores s of one list:

- Labels: -log( e^s(labelled) / (e^s(labelled) + sum of e^s(negatives)) ), the mean over the labelled documents. Unlabelled documents above the filter threshold are simply left out.
- Teacher: KL divergence = sum of p * log(p / q), where p is the teacher's softmax over the list and q the student's.
- Labels + teacher: the mean of both.

**Why this design.**

- Recipes are compared on MiniLM, because Ettin has probably seen the held-out questions.
- Every run has its own process and its own GPU. Two threads in one process would share PyTorch's random numbers, and a run could not be repeated.
- The notebook runs the project's own files and not a copy, so the tested code is the code that trains.
- The notebook makes the choices by fixed rules. The import computes the held-out scores and the choices again and refuses anything else.

**Pitfalls.**

- The scaler starts with a factor that is too large and skips the first updates until it fits. That is normal. Our first test expected the same weights with and without mixed precision, and was wrong.
- A few questions have up to 23 labelled documents. With "at most 6" and only 20 + 5 candidates, some lists would have had fewer than 16 documents, so these lists take more labelled ones.
- This Mac's CPU is extremely slow in float16. Real models were only tested in float32 here. Float16 is first tested on Kaggle, by the smoke test.
- The notebook needs the TRAIN labels and teacher scores. They are not published, so the built `.ipynb` is git-ignored and must stay private on Kaggle.

## 18. v3, part 5: the trained students and the DEV comparison

**What.** All students are trained (57 minutes on two T4s), checked, compared once on DEV and timed on this Mac. Nothing was trained or changed after DEV was seen. TEST was not used.

**Result in one sentence.** ettin-17m, trained on labels and teacher scores, reranking DenseOn's top 50 and blended with DenseOn, is a **success by the rules** (better than DenseOn, under 500 ms), **but we could not show that our training caused it**.

**Held-out TRAIN** (`reports/v3_held_out.json`, student alone, top 20, nDCG@10; DenseOn has 0.576).

| | Untrained | Labels | Teacher | Labels + teacher | Without the filter |
|---|---|---|---|---|---|
| MiniLM | 0.462 | 0.480 | 0.488 | **0.490** | 0.487 |
| ettin-17m (seeds 0 / 1 / 2) | 0.490 | | | 0.508 / 0.508 / 0.508 | |

- Labels + teacher won. It is better than labels only (+0.010, 95% interval +0.001 to +0.019), but its lead over teacher only (+0.002) may be chance.
- The filter gives +0.003 (-0.002 to +0.008). That is no proof that it helps.
- The three seeds differ by 0.0004, so the random order of training hardly matters. This says nothing about other questions.

**Curves** (`reports/v3_curves.png`). Every run made all 1,250 steps. In two runs the patience ran out exactly at the last step, so nothing was cut off. The best steps lie between 628 and 1,250, and the weights of the best step were kept. After it, the held-out score fell by at most 0.003. That is no clear overfitting. The strongest hint is "labels only": its best step is in the middle, while the training loss went on falling. The teacher's scores seem to make training steadier, but this is one seed.

**DEV** (`reports/v3_dev.md`, 500 questions).

| System | nDCG@10 (95% CI) | Minus DenseOn (95% CI) |
|---|---|---|
| DenseOn | 0.569 (0.537 to 0.600) | |
| ettin-17m trained, alone@20 | 0.505 (0.474 to 0.537) | -0.064 (-0.083 to -0.045) |
| ettin-17m trained, blended@20 | 0.577 (0.545 to 0.609) | +0.008 (+0.001 to +0.016) |
| ettin-17m untrained, blended@50 | 0.578 (0.546 to 0.610) | +0.009 (+0.002 to +0.017) |
| **ettin-17m trained, blended@50** | **0.580 (0.548 to 0.611)** | **+0.011 (+0.003 to +0.019)** |
| v2 quality | 0.602 (0.570 to 0.633) | +0.033 (+0.022 to +0.045) |

**Latency** (`reports/v3_latency.json`, full system, 50 questions, plugged in): p95 is 206 ms for 20 documents and 379 ms for 50. DenseOn alone has 36 ms.

**The success rules, as written before training.**

| Rule | Met | Why |
|---|---|---|
| Success: better than DenseOn and p95 under 500 ms | **yes** | +0.011, adjusted p = 0.022; 379 ms |
| Our training helped | no | +0.002 over untrained in the same form, adjusted p = 0.48 |
| As good as v2 quality | no | -0.022, interval -0.032 to -0.012, must lie above -0.010 |
| Stretch goal: better than v2 quality | no | it is significantly worse |

The finalist keeps 33% of the teacher's gain (95% interval 12% to 55%).

**How to read this honestly.**

- The gain is small, and it costs about ten times DenseOn's latency.
- Alone, every student is much worse than DenseOn. A small reranker helps only as a second opinion: the best weight for it is 0.2.
- Training clearly improved the students when they work alone. After blending, almost nothing of that is left: the published Ettin model blended the same way is nearly as good. Ettin had probably been trained on FiQA before, so there was less to gain.
- The success depends on depth 50. At depth 20 the adjusted p is 0.054, just above the limit. Depth 50 was allowed because it is significantly better than 20 (adjusted p = 0.042) and fast enough. Both are close to 0.05, so this is a weak success.
- Before the latency was measured, we already knew that it would decide the result. The measuring script was committed before DEV was used and was run once.
- DEV has been used for many choices since v1. Only a new, single TEST evaluation could confirm the result, and it needs its own plan.

**Key formula.** Final score = 0.2 * z(ettin-17m) + 0.8 * z(DenseOn) over DenseOn's top 50. The DEV scores above are held out: each question uses a weight chosen without its own fold.

**Pitfalls.**

- Choosing the form and testing it share one Holm correction, and some tests depend on the choice. The code repeats the step until the choice and its own tests agree.
- macOS starts maintenance jobs when the Mac is plugged in. The measurement waited until they were idle.
- "Better than untrained" when working alone is not the same as "better in the final system". Always test the system that is really used.

**In the README.** The v3 section is marked "DEV results, TEST not run yet", so nobody compares it with the v1 and v2 TEST tables. `scripts/build_readme.py` fills its two tables from `v3_held_out.json`, `v3_dev.json` and `v3_latency.json`. The section also says what did not work: training gave no significant gain after blending.

## 19. v3, part 6: the TEST evaluation, and the end of v3

**What was done.** The finalist, its blend weights and the checksums of its weights were frozen in `reports/v3_final.json`. The plan (`reports/v3_test_plan.md`) was committed and pushed before the run. `scripts/eval_test.py --v3` then scored the 648 TEST questions once on this Mac. It saves every ranking before it loads a label and refuses to run again.

**Result** (`reports/v3_test_comparison.json`).

| System | nDCG@10 on TEST (95% CI) |
|---|---|
| DenseOn alone | 0.539 (0.511 to 0.566) |
| ettin-17m untrained, blended | 0.542 (0.514 to 0.569) |
| **ettin-17m trained, blended** | **0.547 (0.519 to 0.574)** |
| v2 quality, from its own report | 0.581 (0.554 to 0.608) |

| Planned test | Difference (95% CI) | p (Holm, 4) |
|---|---|---|
| trained against DenseOn, nDCG@10 | +0.008 (+0.002 to +0.014) | 0.017 |
| trained against DenseOn, MRR@10 | +0.010 (+0.002 to +0.018) | 0.043 |
| trained against untrained, nDCG@10 | +0.005 (+0.001 to +0.009) | 0.043 |
| trained against untrained, MRR@10 | +0.007 (+0.000 to +0.014) | 0.043 |

**What it means.**

- The gain over DenseOn was confirmed on new questions. It is real but small.
- On DEV, training gave no significant gain after blending (+0.002, p = 0.48). On TEST it did (+0.005, p = 0.043). These do not contradict each other: "not significant" never meant "no effect", and both results fit a very small gain. Both must be reported. Showing only the better one would be cherry-picking.
- **Hypothesis, not tested:** little of the training is left after blending because the teacher already contained DenseOn (0.4 of its score). The student partly learned DenseOn's opinion, which the blend adds anyway. A test would be a student trained on Qwen's scores alone. We did not do it.

**Decision.** DenseOn alone is the live system: +0.008 is not worth about ten times the latency (p95 379 ms against 36 ms). Statistically significant is not the same as useful.

**Pitfall.** The Mac went to sleep with its lid closed during the run. The run continued when it woke up. `caffeinate -i` does not prevent sleep when the lid is closed.

## 20. The search service

**What was built.** A small HTTP service with FastAPI for the live system, DenseOn alone. `GET /health` says whether it is ready. `POST /search` takes a question, `top_k` and an optional `rerank`, and returns ids, scores, texts and the time of each step.

**Why this design.**

- **Two files.** `service.py` holds the search engine and knows nothing about HTTP. `api.py` checks the input and calls the engine. The tests pass a toy engine with three documents, so they need no download.
- **Load once.** The models and the index are loaded at startup. The server accepts requests only after that, so the first user does not wait for the loading.
- **One search at a time.** A lock lets one search run while the others wait. One search already uses several cores. Running ten together would not be faster and would need more memory. The waiting time is returned as `wait_ms`.
- **Strict input.** Empty questions, a `top_k` above 50 and misspelled fields get the error 422. 50 is the reranker's depth, so every returned score is a real one.
- **No data in the image.** The FiQA terms allow non-commercial use only. So texts, vectors and models are built into `artifacts/service` and mounted read-only. `.dockerignore` lets only the code and the package list reach the build.

**Check.** For 25 DEV questions the service returned the same top 10 as the saved rankings, with and without the reranker, on the Mac and in Docker.

**Load test** (`reports/api_load.json`, Docker on the M2, plugged in).

| Mode | Users | p50 | p95 | Requests per second |
|---|---|---|---|---|
| DenseOn | 1 | 57 ms | 70 ms | 17.3 |
| DenseOn | 5 | 285 ms | 306 ms | 17.6 |
| DenseOn | 10 | 647 ms | 695 ms | 15.4 |
| DenseOn + reranker | 1 | 0.94 s | 1.25 s | 1.0 |
| DenseOn + reranker | 5 | 4.84 s | 5.44 s | 1.0 |
| DenseOn + reranker | 10 | 9.91 s | 10.67 s | 1.0 |

**Key formula.** Little's law: users in the system = requests per second * time per request. Check: 17.6 * 0.285 s is about 5 users. When the throughput is at its limit, twice as many users means twice the waiting time. For more throughput one needs more machines or batching, not more threads.

**Pitfalls.**

- **Too many threads.** The first load test showed 134 ms for one user in Docker, but about 34 ms directly on the Mac. PyTorch had started 8 threads in Docker, also on the four slow cores. With 2 threads a search took about 55 ms. The image now uses 2. The reranker would be faster with 4, but it is not the live mode. Always compare a new measurement with an old one: the first number looked normal on its own.
- Docker on a Mac runs inside a small Linux computer, so these numbers are not those of a real Linux server.
- After plugging in, macOS indexed files for some minutes. The test waited until that was over.
