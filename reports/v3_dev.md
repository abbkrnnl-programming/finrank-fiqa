# v3 on DEV: the students against DenseOn and v2 quality

Written by `scripts/compare_students.py` from the same numbers as `v3_dev.json`. 500 questions. Blended scores are held out (5-fold cross-validation). The finalist is the mean of 3 seeds.

| System | nDCG@10 (95% CI) | MRR@10 | Minus DenseOn (95% CI) | Better / worse | Weight |
|---|---|---|---|---|---|
| DenseOn | 0.569 (0.537 to 0.600) | 0.648 |  |  |  |
| v2 quality | 0.602 (0.570 to 0.633) | 0.674 | +0.033 (+0.022 to +0.045) | 160 / 72 |  |
| minilm-l6 untrained, alone@20 | 0.457 (0.426 to 0.488) | 0.507 | -0.112 (-0.133 to -0.091) | 77 / 244 |  |
| minilm-l6 untrained, blended@20 | 0.574 (0.542 to 0.605) | 0.655 | +0.005 (-0.002 to +0.012) | 80 / 78 | 0.20 |
| minilm-l6 untrained, alone@50 | 0.415 (0.383 to 0.446) | 0.476 | -0.154 (-0.178 to -0.131) | 63 / 268 |  |
| minilm-l6 untrained, blended@50 | 0.570 (0.538 to 0.601) | 0.650 | +0.001 (-0.005 to +0.007) | 66 / 73 | 0.15 |
| minilm-l6 trained, alone@20 | 0.499 (0.468 to 0.531) | 0.554 | -0.070 (-0.090 to -0.050) | 98 / 218 |  |
| minilm-l6 trained, blended@20 | 0.576 (0.544 to 0.608) | 0.656 | +0.007 (+0.001 to +0.014) | 81 / 65 | 0.20 |
| minilm-l6 trained, alone@50 | 0.455 (0.423 to 0.487) | 0.520 | -0.114 (-0.137 to -0.091) | 81 / 246 |  |
| minilm-l6 trained, blended@50 | 0.577 (0.545 to 0.608) | 0.656 | +0.008 (+0.001 to +0.015) | 80 / 61 | 0.15 |
| ettin-17m untrained, alone@20 | 0.492 (0.459 to 0.524) | 0.547 | -0.077 (-0.098 to -0.057) | 103 / 217 |  |
| ettin-17m untrained, blended@20 | 0.573 (0.540 to 0.604) | 0.650 | +0.004 (-0.004 to +0.012) | 100 / 78 | 0.25 |
| ettin-17m untrained, alone@50 | 0.446 (0.414 to 0.479) | 0.517 | -0.123 (-0.146 to -0.100) | 78 / 243 |  |
| ettin-17m untrained, blended@50 | 0.578 (0.546 to 0.610) | 0.657 | +0.009 (+0.002 to +0.017) | 103 / 71 | 0.25 |
| ettin-17m trained, alone@20 | 0.505 (0.474 to 0.537) | 0.564 | -0.064 (-0.083 to -0.045) | 102 / 216 |  |
| ettin-17m trained, blended@20 | 0.577 (0.545 to 0.609) | 0.658 | +0.008 (+0.001 to +0.016) | 98 / 85 | 0.25 |
| ettin-17m trained, alone@50 | 0.469 (0.436 to 0.501) | 0.536 | -0.100 (-0.123 to -0.078) | 93 / 239 |  |
| ettin-17m trained, blended@50 | 0.580 (0.548 to 0.611) | 0.660 | +0.011 (+0.003 to +0.019) | 110 / 84 | 0.20 |

## The 8 planned tests of the finalist (ettin-17m, recipe both)

| Comparison | Difference | p | p (Holm, 8) |
|---|---|---|---|
| alone@20 vs DenseOn | -0.064 | 0.0001 | 0.0008 |
| blended@20 vs DenseOn | +0.008 | 0.0272 | 0.0544 |
| alone@50 vs DenseOn | -0.100 | 0.0001 | 0.0008 |
| blended@50 vs DenseOn | +0.011 | 0.0055 | 0.0220 |
| blended@20 vs alone@20 | +0.072 | 0.0001 | 0.0008 |
| chosen form: 50 vs 20 | +0.003 | 0.0140 | 0.0420 |
| chosen vs untrained | +0.002 | 0.4767 | 0.4767 |
| chosen vs v2 quality | -0.022 | 0.0002 | 0.0010 |

Chosen by the rules: **blended@50**.

## Share of the teacher's gain that the finalist keeps

| Form | Share | 95% interval |
|---|---|---|
| alone@20 | -193% | -341% to -112% |
| blended@20 | 25% | 4% to 46% |
| alone@50 | -304% | -511% to -194% |
| blended@50 | 33% | 12% to 55% |

## Success rules

| Rule | Met |
|---|---|
| better than denseon | yes |
| fast enough | yes |
| success | yes |
| our training helped | no |
| as good as v2 quality | no |
| stretch goal | no |
