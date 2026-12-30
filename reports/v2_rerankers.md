# v2 rerankers and ensembles on DEV

Written by `scripts/compare_rerankers_v2.py` from the same numbers as `v2_rerankers.json`. 500 queries, held-out scores for every mix. Weights are the best ones on all of DEV, in the order of the name.

| System | nDCG@10 (95% CI) | MRR@10 | p against DenseOn (Holm, 20) | p against the best (Holm) | Weights |
|---|---|---|---|---|---|
| denseon | 0.569 (0.537 to 0.600) | 0.648 | | | |
| qwen@20 | 0.561 (0.529 to 0.592) | 0.617 | 0.7879 |  |  |
| mxbai@20 | 0.567 (0.534 to 0.599) | 0.644 | 0.8182 |  |  |
| bge@20 | 0.514 (0.482 to 0.545) | 0.573 | 0.0020 |  |  |
| **qwen+denseon@20** | 0.602 (0.570 to 0.633) | 0.674 | 0.0020 | 0.694 | 0.60 / 0.40 |
| mxbai+denseon@20 | 0.596 (0.563 to 0.628) | 0.670 | 0.0020 | 0.333 | 0.45 / 0.55 |
| bge+denseon@20 | 0.577 (0.545 to 0.609) | 0.656 | 0.1800 |  | 0.25 / 0.75 |
| qwen@50 | 0.553 (0.521 to 0.584) | 0.610 | 0.5263 |  |  |
| mxbai@50 | 0.555 (0.522 to 0.587) | 0.634 | 0.5435 |  |  |
| bge@50 | 0.481 (0.448 to 0.514) | 0.551 | 0.0020 |  |  |
| qwen+denseon@50 | 0.605 (0.573 to 0.636) | 0.675 | 0.0020 | best | 0.55 / 0.45 |
| mxbai+denseon@50 | 0.591 (0.558 to 0.623) | 0.663 | 0.0020 | 0.018 | 0.45 / 0.55 |
| bge+denseon@50 | 0.576 (0.544 to 0.608) | 0.654 | 0.4970 |  | 0.35 / 0.65 |
| qwen+mxbai+denseon@20 | 0.599 (0.567 to 0.631) | 0.667 | 0.0020 | 0.333 | 0.50 / 0.10 / 0.40 |
| qwen+bge+denseon@20 | 0.602 (0.570 to 0.633) | 0.674 | 0.0020 | 0.694 | 0.60 / 0.00 / 0.40 |
| mxbai+bge+denseon@20 | 0.592 (0.559 to 0.624) | 0.663 | 0.0020 | 0.059 | 0.50 / 0.05 / 0.45 |
| qwen+mxbai+denseon@50 | 0.600 (0.568 to 0.632) | 0.667 | 0.0020 | 0.333 | 0.50 / 0.05 / 0.45 |
| qwen+bge+denseon@50 | 0.605 (0.573 to 0.636) | 0.675 | 0.0020 | 1.000 | 0.55 / 0.00 / 0.45 |
| mxbai+bge+denseon@50 | 0.591 (0.558 to 0.623) | 0.662 | 0.0020 | 0.016 | 0.45 / 0.00 / 0.55 |
| qwen+mxbai+bge+denseon@20 | 0.599 (0.567 to 0.631) | 0.667 | 0.0020 | 0.333 | 0.50 / 0.10 / 0.00 / 0.40 |
| qwen+mxbai+bge+denseon@50 | 0.598 (0.566 to 0.630) | 0.668 | 0.0020 | 0.016 | 0.50 / 0.05 / 0.00 / 0.45 |

Chosen by the rules: **qwen+denseon@20**.

## Failures on the top 20

A failure is a query with no relevant document in the top 10. For 66 of 500 queries the top 20 holds no relevant document, so no reranker can fix them. All four systems fail together on 73 queries, 7 of them fixable.

| Pair | Fails: first / second / both | Overlap | Fixable: first / second / both | Overlap, fixable | Correlation of nDCG@10 | Mix | Gain over the better one |
|---|---|---|---|---|---|---|---|
| denseon + qwen | 92 / 86 / 74 | 0.71 | 26 / 20 / 8 | 0.21 | 0.82 | 0.602 | +0.033 |
| denseon + mxbai | 92 / 95 / 80 | 0.75 | 26 / 29 / 14 | 0.34 | 0.84 | 0.596 | +0.027 |
| denseon + bge | 92 / 98 / 81 | 0.74 | 26 / 32 / 15 | 0.35 | 0.81 | 0.577 | +0.008 |
| qwen + mxbai | 86 / 95 / 79 | 0.77 | 20 / 29 / 13 | 0.36 | 0.87 | 0.582 | +0.015 |
| qwen + bge | 86 / 98 / 76 | 0.70 | 20 / 32 / 10 | 0.24 | 0.82 | 0.568 | +0.007 |
| mxbai + bge | 95 / 98 / 83 | 0.75 | 29 / 32 / 17 | 0.39 | 0.85 | 0.568 | +0.001 |

Spearman correlation with the gain, over only 6 pairs: overlap -0.09, fixable overlap -0.60, nDCG@10 correlation -0.20.

## Failures on the top 50

A failure is a query with no relevant document in the top 10. For 43 of 500 queries the top 50 holds no relevant document, so no reranker can fix them. All four systems fail together on 61 queries, 18 of them fixable.

| Pair | Fails: first / second / both | Overlap | Fixable: first / second / both | Overlap, fixable | Correlation of nDCG@10 | Mix | Gain over the better one |
|---|---|---|---|---|---|---|---|
| denseon + qwen | 92 / 89 / 66 | 0.57 | 49 / 46 / 23 | 0.32 | 0.76 | 0.605 | +0.036 |
| denseon + mxbai | 92 / 97 / 72 | 0.62 | 49 / 54 / 29 | 0.39 | 0.79 | 0.591 | +0.022 |
| denseon + bge | 92 / 118 / 74 | 0.54 | 49 / 75 / 31 | 0.33 | 0.75 | 0.576 | +0.007 |
| qwen + mxbai | 89 / 97 / 75 | 0.68 | 46 / 54 / 32 | 0.47 | 0.84 | 0.572 | +0.017 |
| qwen + bge | 89 / 118 / 74 | 0.56 | 46 / 75 / 31 | 0.34 | 0.77 | 0.558 | +0.005 |
| mxbai + bge | 97 / 118 / 86 | 0.67 | 54 / 75 / 43 | 0.50 | 0.81 | 0.554 | -0.001 |

Spearman correlation with the gain, over only 6 pairs: overlap +0.03, fixable overlap -0.54, nDCG@10 correlation -0.20.
