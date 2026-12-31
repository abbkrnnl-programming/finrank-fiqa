# v3 plan: a small, fast reranker trained on FiQA TRAIN and teacher scores

Status: **approved on 2026-12-31**, with additions made before any training: how the student is used
(section 4), the share of the teacher's gain (sections 7 and 8) and TRAIN against DEV (section 1). The
rules are now fixed. TEST is not used anywhere in v3. If a v3 system is frozen later, its single TEST evaluation
needs its own plan and its own approval.

**Goal.** A reranker that runs on this Mac in under 500 ms per question and is better than DenseOn alone.
Beating the v2 quality system (`qwen+denseon@20`, DEV nDCG@10 0.602) is a stretch goal.

**Idea.** The v2 quality system is good but needs a GPU. Its scores can teach a small model. Only few
documents have labels, and the DEV errors looked like many good answers have none. So an unlabelled
document is not automatically a wrong one. That is an impression from reading 20 of the worst queries. The verdicts are not
filled in yet, so no rate is known.

## 1. What we found while planning

**The Ettin rerankers have already seen FiQA TRAIN.** They are the strongest small rerankers we found.
Their [training data](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data) has a part
called `rerank_fiqa` with 352,000 pairs, scored by mxbai-rerank-large-v2. We compared 107 randomly
sampled rows with our questions: all 107 questions are in TRAIN and none is in DEV. We did not
compare with TEST. Consequences:

- For Ettin, "untrained" really means "already trained once on FiQA by somebody else". Our training can
  add less, and its scores on held-out TRAIN questions are too high.
- It is still allowed: TRAIN is there for training, and the sample shows no DEV question.

**The same may be true for DenseOn.** The FiQA part comes from
[a dataset of DenseOn's authors](https://huggingface.co/datasets/lightonai/embeddings-fine-tuning). Its
FiQA part has 14,166 rows, exactly the number of TRAIN labels. The model card says that DenseOn itself was trained on
another, unpublished dataset, so this is a strong hint and no proof. Our own memorization check found no
sign of it (`reports/v2_embedders.json`: the lead on TRAIN is 0.005 smaller than on DEV).

**Labels do not leak between the splits.** No labelled document is shared by TRAIN and DEV, and no
question is identical.

**TRAIN is not easier than DEV** (`reports/v3_train_dev.json`, all 5,500 TRAIN questions).

| | TRAIN | DEV |
|---|---|---|
| DenseOn nDCG@10 (95% CI) | 0.561 (0.552 to 0.571) | 0.569 (0.537 to 0.600) |
| BM25 nDCG@10 | 0.251 | 0.269 |
| Labelled documents: median rank with DenseOn | 6 | 6 |
| Labelled documents in DenseOn's top 1 / 10 / 20 / 100 | 21% / 60% / 69% / 86% | 23% / 60% / 69% / 87% |
| Questions with a labelled document in the top 20 | 89% | 87% |

- TRAIN minus DEV is -0.008 for DenseOn (95% interval -0.040 to +0.026), so there is no sign that TRAIN is
  easier.
- BM25 has learned nothing from FiQA. DenseOn's lead over it is 0.011 larger on TRAIN, but the interval
  (-0.019 to +0.041) includes 0. If DenseOn has seen TRAIN, it did not become clearly better on it.
- **For training:** nothing has to be corrected. The student sees lists on TRAIN that are as difficult as
  those on DEV, and the DenseOn part of the teacher is not inflated. An easier TRAIN would have meant
  too few hard cases and a teacher that trusts DenseOn too much.
- This says nothing about Qwen. We compare its scores on the held-out questions and on DEV when they are
  here.

## 2. Data (stage 1)

- DenseOn ranks the top 100 for all 5,500 TRAIN questions (done, `runs/denseon_train.trec`).
- **Held-out set:** 500 random TRAIN questions (seed 0). They are never trained on. They are used for early
  stopping, the filter threshold, learning rates and all choices before the final comparison. These
  choices look at the student alone, without DenseOn. The other
  5,000 are for training.
- **Scored by Qwen3-Reranker-4B** on Kaggle, with the v2 settings and checks, for every question:

| Documents | Pairs | Why |
|---|---|---|
| DenseOn's top 20 | 110,000 | the documents that the system reorders |
| 5 random ones from ranks 21-100 | 27,500 | negatives from deeper ranks, needed for depth 50 and 100 |
| labelled documents outside of both | 4,198 | otherwise they have no teacher score |
| 15 random corpus documents | 82,500 | only for the random-negatives ablation, and only if the best variant uses a teacher |

The notebook gets the lists sorted by document id, without labels.

**Training list:** 16 documents per question. All labelled ones (at most 6), then about two thirds of
the rest from the top 20 and one third from ranks 21-100.

**Teachers.**

- Main teacher: the frozen blend, 0.6 * z(Qwen) + 0.4 * z(DenseOn).
- The blend is only defined on the top 20. For every other document we use the mean and standard
  deviation of the same question's top 20. This is an extension and not the frozen system itself.
- Compared with Qwen alone in two ways: which one ranks the held-out questions better, and which one
  makes the better student (two extra runs).
- The weights 0.6 / 0.4 were chosen on DEV in v2, so a little DEV information is in the teacher.

## 3. The filter for missing labels

An unlabelled document with a high teacher score is not used as a negative. It stays in the teacher
part of the loss, which does not call it wrong.

- **The filter uses Qwen's raw score, not the blend.** A z-score only compares documents of one question, so
  every question would have "high" documents. Qwen's raw score means the same for every question.
- **Threshold candidates:** the 10th, 25th, 50th and 75th percentile of Qwen's scores for the labelled
  documents of the held-out questions. The 25th means: remove an unlabelled document if it scores
  higher than the weakest quarter of the labelled ones.
- **Choice:** train MiniLM with labels only, once per threshold and once without a filter. The threshold with the
  highest held-out nDCG@10 wins. Within 0.002, the one that removes fewer documents wins.
- MiniLM is used because it has not seen the held-out questions.
- **Weak point:** the held-out labels are incomplete too, so this measurement is somewhat biased against
  the filter. We also report how many documents each threshold removes.

## 4. Students

Measured on this Mac's CPU (`reports/v3_student_latency.json`): median for the reranking step, one
question at a time, at most 512 tokens per pair, plugged in. Only 20 questions for 20 pairs and 10 for the
others, so there is no p95 yet. DenseOn adds about 33 ms (`reports/v2_embedder_latency.json`).

| Model | Parameters | Licence | 20 pairs | 50 pairs | 100 pairs | Seen FiQA TRAIN? |
|---|---|---|---|---|---|---|
| **[ettin-reranker-17m-v1](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1)** | 16.9M | Apache 2.0 | **141 ms** | 290 ms | 540 ms | yes |
| **[ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)** | 22.7M | Apache 2.0 | **297 ms** | 628 ms | 1,170 ms | card names MS MARCO only |
| [ettin-reranker-32m-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1) | 32.0M | Apache 2.0 | 334 ms | 697 ms | 1,305 ms | yes |
| [ettin-reranker-68m-v1](https://huggingface.co/cross-encoder/ettin-reranker-68m-v1) | 68.4M | Apache 2.0 | 993 ms | 2,096 ms | 4,000 ms | yes |

**Suggestion: ettin-17m and MiniLM-L6.**

- ettin-17m is the fastest, and the only one that can rerank 50 documents in under 500 ms.
- MiniLM is the clean control. It shows what our training is worth on a model that has not seen FiQA. It is
  also the small model of v1, where it made the ranking worse at larger depths.
- ettin-32m is the alternative to MiniLM if quality matters more to you than a clean comparison. 68m is
  too slow.

**How the student is used.** DenseOn finds the top 100. The student scores the best 20 of them (or 50 or
100, section 7), and only these are reordered. Two forms are compared on DEV:

- **alone:** sorted by the student's score;
- **blended:** w * z(student) + (1 - w) * z(DenseOn), z-scores over the reranked documents of one question.

w comes from 0, 0.05, ..., 1 and is chosen by the same 5-fold cross-validation on DEV as in v2 (seed 0).
Every question is scored with a weight that was chosen without its fold, and only this held-out score
counts. The three seeds of a finalist share one weight per fold, chosen on their mean. Each depth and each
untrained student gets its own weights in the same way. The weight to keep is the best one on all of DEV.

**Rule:** a finalist is used blended if that is significantly better than alone (section 7), otherwise
alone, because that is simpler. Blending costs almost no time: DenseOn's scores are already there.

## 5. Training (stages 2 to 4)

| Variant | Loss |
|---|---|
| untrained | none, the published model |
| labels only | each labelled document against the negatives of its list (softmax cross-entropy) |
| teacher only | KL divergence between the teacher's and the student's softmax over the list |
| both | the mean of the two, not tuned |

Fixed for all runs: AdamW, 8 lists per step (625 steps per epoch), at most 3 epochs, 10% warm-up, 4
evaluations per epoch, early stopping after 4 evaluations without a new best, seed 0. Each variant
tries two learning rates (3e-5 and 1e-4), so none gets more tuning than another.

| Stage | What | Runs |
|---|---|---|
| 2 | Filter threshold: 4 thresholds and no filter, MiniLM | 5 |
| 3 | 2 students x 3 trained variants x 2 learning rates | 12 |
| 3 | Qwen alone as the teacher, best teacher variant of each student | 2 |
| 4 | Ablation: no filter, for each student's best variant that uses labels | 2 |
| 4 | Ablation: random instead of hard negatives, for each student's best variant | 2 |
| 4 | Seeds 1 and 2 for the two finalists | 4 |

**Finalists:** the best variant of each student on the held-out questions. So each student has one, because
Ettin's held-out scores are too high to compare with MiniLM's.

Hard negatives come from DenseOn's top 100, random ones from the whole corpus. The ablations use one
seed, so small differences there are only hints.

**You write the loop.** `train()` in `src/finrank/train_student.py` has a docstring and no body. The 12 tests in
`tests/test_train_student.py` describe what it must do. They are marked as expected failures until then. The notebook will
contain your function, so stage 2 starts after it passes. I write the data, losses, evaluation and notebooks.

## 6. Optional: LoRA on Qwen3-Reranker-4B (stage 5)

This is the most realistic way to beat v2 quality, but the result needs a GPU and does not help the Mac goal.

- LoRA with rank 16 on the attention layers, labels only with the filter, 8 documents per question, 1
  epoch, 1 seed. The teacher is this model itself, so its scores teach little.
- About 4.8 hours on two T4s, 7.2 with a margin. It fits in one session, with checkpoints.
- Risk: the T4 has no bfloat16, and training in float16 can become unstable. A trial of 100 steps comes first.
- **Decided: it waits until after stage 4** and needs a separate yes then, **before** the DEV comparison.

## 7. Final comparison on DEV (stage 6)

DEV is used once, after everything above is frozen and committed. All results are nDCG@10 with a 95%
confidence interval, MRR@10, and wins and losses. A finalist's score is the mean of its three seeds
for each question. The weights to keep are those of the seed that is best on the held-out questions.

**Tests:** paired randomization test on nDCG@10, one Holm correction over all of these:

1. each finalist at depth 20, alone and blended, against DenseOn (4 tests)
2. each finalist blended against alone (2). This decides the form for everything below
3. each finalist against the same student untrained, in the same form (2)
4. the better finalist at depth 50 and at depth 100, each against depth 20 (2)
5. the better finalist at its chosen depth against v2 quality (1)
6. Qwen with LoRA, blended with DenseOn, against v2 quality (1, only if stage 5 ran)

The better finalist is the one with the higher nDCG@10 in its chosen form.

**Share of the teacher's gain.** For each finalist in its chosen form, and for the better one at each depth:

(student - DenseOn) / (v2 quality - DenseOn), with mean nDCG@10 on DEV.

- v2 quality gains 0.033 on DEV (0.569 to 0.602, held-out weights). 100% means that the student keeps
  all of it, 0% nothing, and less than 0% that it is worse than DenseOn.
- The 95% interval comes from 10,000 resamples of the questions, the same questions for all three systems
  (`kept_share` in `src/finrank/evaluate.py`).
- The interval will be wide, because the teacher's gain is small and 500 questions are few. The share is
  reported next to the tests and decides nothing.

**Depth.** The better finalist reranks 20, 50 and 100 documents, and each depth gets its own latency
measurement (50 questions, plugged in, with DenseOn included). The form stays the one chosen for depth
20. A larger depth is chosen only if it is significantly better than 20 **and** its p95 is under 500 ms.
By the numbers above, 100 is probably too slow for both students, and 50 for MiniLM.

## 8. Success rules

| Result | Rule |
|---|---|
| **Success** | significantly better than DenseOn (adjusted p < 0.05) **and** p95 of the full system under 500 ms |
| **Our training helped** | significantly better than the same student untrained |
| **As good as v2 quality** | the 95% interval of the difference lies above -0.01 |
| **Stretch goal** | significantly better than v2 quality |

Always reported next to these: the share of the teacher's gain that the student keeps, with its interval.
It has no pass mark.

If the success rule fails, the result is reported as negative and DenseOn stays the fast system.

**How small a difference can we see?** If differences vary as much as between v2 quality and DenseOn on DEV
(standard deviation 0.131), 500 questions find a true difference of about 0.016 in 80% of cases, for a
single test. Smaller gains will often stay unproven.

DEV was used for many v2 choices, so v2 quality is probably a little too good there. That makes the
stretch goal harder, not easier.

## 9. Stopping rules

- **Before training:** stop if the teacher is not significantly better than DenseOn on the held-out
  questions. Then it has nothing to teach.
- **Every run:** early stopping as above. Stop at once if a loss is NaN or infinite.
- **After stage 3:** if no trained student beats its untrained version on the held-out questions, skip
  stage 4 and compare on DEV what exists. No new variants.
- **Time:** the first 100 steps measure the speed. If a stage would take more than twice its estimate, stop and
  ask. The whole of v3 without LoRA gets at most 25 hours.
- **After DEV:** no more training, thresholds or weights. A new idea is v4.

## 10. GPU hours

Hours of a Kaggle session with two T4s. The students need one GPU each, so two runs go at the same time.

| Stage | Estimate | With margin (x1.5) |
|---|---|---|
| 1. Teacher scores, 141,698 pairs | 3.4 | 5.1 |
| 2. Filter threshold, 5 runs | 2.0 | 2.9 |
| 3. Variants and teachers, 14 runs | 4.6 | 6.8 |
| 4. Ablations and seeds, 8 runs | 2.6 | 3.9 |
| 4. Teacher scores for random negatives, only if needed | 2.0 | 3.0 |
| 6. Students on DEV, top 100 | 0.2 | 0.3 |
| **Without LoRA** | **14.7** | **22.0** |
| 5. LoRA, optional | 4.8 | 7.2 |
| **With LoRA** | **19.5** | **29.2** |

**Where the numbers come from.** They are estimates, not measurements.

- Teacher: 11.6 pairs per second, measured in the two v2 notebooks.
- Student: MiniLM scored 361 pairs per second on one T4 in v1. Training is assumed to cost three times
  as much as scoring. A run has 3 x 80,000 training pairs and 13 evaluations of 10,000 pairs, which gives 0.65
  hours. The same is assumed for ettin-17m, which is about twice as fast on the Mac.
- LoRA: 40,000 pairs at a quarter of the scoring speed, plus evaluations.

Kaggle [describes](https://www.kaggle.com/docs/efficient-gpu-usage.md) a weekly GPU quota of 30 hours, sometimes more. So plan two weeks. We found no
official statement on whether two T4s count double: check your quota page after stage 1.

## 11. Log of every run

One JSON per run in `reports/v3_runs/`: all settings, seed, git hash, GPU, package versions, time, the
loss and held-out curve (every history row of `train()`), the best step and the final metrics. The rankings go to
`runs/` as usual. A plot shows the curves of all runs. Weights go to `artifacts/`, not into git. The import
re-scores 50 pairs per student on this Mac (limit 0.01).

## 12. Licences: may we publish the weights?

| Source | What it says |
|---|---|
| [FiQA organisers](https://sites.google.com/view/fiqa/home) | training and test data for non-commercial use only |
| [BEIR copy of FiQA](https://huggingface.co/datasets/BeIR/fiqa) | tagged CC BY-SA 4.0, which contradicts the line above |
| [MS MARCO](https://microsoft.github.io/msmarco/) | non-commercial research only; part of the training of MiniLM and Ettin |
| Ettin, MiniLM, Qwen3-Reranker-4B, DenseOn | Apache 2.0: changing and publishing is allowed if licence and notices are kept |

- The models are no obstacle. The data is: the weights would be trained on FiQA.
- Whether a model counts as a derivative of its training data is legally unsettled. This is our reading and
  no legal advice.
- **Decided: the weights are not published.** Code, numbers and curves are.
- Texts of FiQA and the lists with teacher scores stay out of git.

## 13. Decisions

- Students: ettin-17m and MiniLM-L6. Limit: p95 of 500 ms. The rules in sections 7 to 9 are approved.
- LoRA waits until after stage 4. The weights are not published.
- The body of `train()` is written by the author of this project, by hand.
- Next: stage 1, the teacher scores. Stage 2 starts when `train()` passes its tests.
