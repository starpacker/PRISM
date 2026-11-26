# Atom-alignment rollout scores

CRPS scores continuous outcomes and Brier score measures binary events. Lower scores indicate better forecasts. Positive gains favor aligned rollouts. Each case averages training seeds. Cases receive equal weight within a protein, proteins receive equal weight within a sequence cluster, and clusters receive equal weight.

The table identifies the lowest-scoring fully paired baseline in each evaluation sample. Its pointwise 95% cluster-bootstrap interval is descriptive after ranking the baselines. The one-sided sign-flip test assumes independent clusters with sign-symmetric paired effects under the null. Holm adjustment covers the 60 planned unseen-protein tests. Unscored, incomplete and untestable comparisons reserve their place in that family. Other folds and intervention controls are exploratory.

Case counts remove duplicate seeds and methods. Each event count gives positive cases. All method scores, paired support counts, cluster effects, raw and adjusted P values, and reasons for abstention appear in [summary.json](summary.json).

## replica

| Task | Metric | Clusters | Cases | Events | Aligned | Strongest paired baseline | Baseline score | Gain [95% CI] | Holm P | Inference |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| 0 radius | CRPS | 24 | 216 | — | 0.04914 | observable | 0.030442 | -0.018698 [-0.031753, -0.008107] | — | tested |
| 1 native_contact | CRPS | 24 | 216 | — | 0.12461 | observable | 0.03681 | -0.087799 [-0.11062, -0.067644] | — | tested |
| 2 block_distance | CRPS | 24 | 216 | — | 0.032912 | observable | 0.018126 | -0.014785 [-0.022099, -0.0088558] | — | tested |
| 3 instability | Brier | 24 | 161 | 27 | 0.14385 | observable | 0.091988 | -0.051863 [-0.091085, -0.017259] | — | tested |
| 4 pair_distance | CRPS | 24 | 648 | — | 0.20538 | observable | 0.098835 | -0.10655 [-0.13858, -0.080965] | — | tested |
| 5 pair_change | Brier | 24 | 648 | 117 | 0.14663 | observable | 0.12239 | -0.024243 [-0.037642, -0.0099178] | — | tested |
| 6 network_loss | Brier | 24 | 471 | 64 | 0.15022 | direct | 0.11914 | -0.031079 [-0.061559, -0.0080812] | — | tested |
| 7 regional_instability | Brier | 24 | 450 | 93 | 0.16184 | observable | 0.1297 | -0.032143 [-0.048118, -0.016772] | — | tested |
| 8 A_first | Brier | 24 | 349 | 56 | 0.1203 | observable | 0.099604 | -0.020697 [-0.046025, 0.0026772] | — | tested |
| 9 recovery | Brier | 22 | 167 | 60 | 0.26047 | observable | 0.16712 | -0.093349 [-0.14726, -0.039813] | — | tested |

## unseen_composition

| Task | Metric | Clusters | Cases | Events | Aligned | Strongest paired baseline | Baseline score | Gain [95% CI] | Holm P | Inference |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| 0 radius | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 1 native_contact | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 2 block_distance | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 3 instability | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 4 pair_distance | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 5 pair_change | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 6 network_loss | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 7 regional_instability | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 8 A_first | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 9 recovery | Brier | 13 | 50 | 29 | 0.42324 | observable | 0.12422 | -0.29902 [-0.39908, -0.20273] | — | tested |

## unseen_protein

| Task | Metric | Clusters | Cases | Events | Aligned | Strongest paired baseline | Baseline score | Gain [95% CI] | Holm P | Inference |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| 0 radius | CRPS | 48 | 432 | — | 0.056162 | observable | 0.034772 | -0.02139 [-0.029588, -0.014314] | 1 | tested |
| 1 native_contact | CRPS | 48 | 432 | — | 0.12016 | observable | 0.037812 | -0.082349 [-0.099023, -0.067813] | 1 | tested |
| 2 block_distance | CRPS | 48 | 432 | — | 0.038096 | observable | 0.022039 | -0.016058 [-0.022021, -0.01168] | 1 | tested |
| 3 instability | Brier | 48 | 300 | 41 | 0.13696 | observable | 0.099442 | -0.037518 [-0.072017, -0.0090424] | 1 | tested |
| 4 pair_distance | CRPS | 48 | 1296 | — | 0.23849 | observable | 0.12553 | -0.11296 [-0.13948, -0.088575] | 1 | tested |
| 5 pair_change | Brier | 48 | 1296 | 280 | 0.16921 | observable | 0.1343 | -0.034917 [-0.045178, -0.024923] | 1 | tested |
| 6 network_loss | Brier | 48 | 915 | 144 | 0.17288 | observable | 0.14842 | -0.02446 [-0.039338, -0.01149] | 1 | tested |
| 7 regional_instability | Brier | 48 | 774 | 170 | 0.19862 | observable | 0.16352 | -0.035105 [-0.055965, -0.017666] | 1 | tested |
| 8 A_first | Brier | 45 | 556 | 81 | 0.15446 | observable | 0.14022 | -0.014247 [-0.03574, 0.0062374] | 1 | tested |
| 9 recovery | Brier | 43 | 340 | 107 | 0.23998 | observable | 0.14323 | -0.096745 [-0.13727, -0.060343] | 1 | tested |

## unseen_query

| Task | Metric | Clusters | Cases | Events | Aligned | Strongest paired baseline | Baseline score | Gain [95% CI] | Holm P | Inference |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| 0 radius | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 1 native_contact | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 2 block_distance | CRPS | 0 | 0 | — | — | — | — | — | — | no rows |
| 3 instability | Brier | 0 | 0 | 0 | — | — | — | — | — | no rows |
| 4 pair_distance | CRPS | 24 | 216 | — | 0.20995 | observable | 0.10317 | -0.10678 [-0.1367, -0.079485] | — | tested |
| 5 pair_change | Brier | 24 | 216 | 19 | 0.090671 | observable | 0.063681 | -0.02699 [-0.041726, -0.013918] | — | tested |
| 6 network_loss | Brier | 24 | 149 | 30 | 0.23312 | observable | 0.17272 | -0.060392 [-0.12025, -0.010027] | — | tested |
| 7 regional_instability | Brier | 24 | 159 | 26 | 0.17538 | direct | 0.12261 | -0.05278 [-0.10954, -0.010984] | — | tested |
| 8 A_first | Brier | 24 | 123 | 20 | 0.17901 | observable | 0.15774 | -0.021262 [-0.076467, 0.024372] | — | tested |
| 9 recovery | Brier | 7 | 35 | 9 | 0.18456 | observable | 0.12055 | -0.064016 [-0.183, 0.051897] | — | tested |
