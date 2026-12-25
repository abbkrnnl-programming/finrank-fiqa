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
