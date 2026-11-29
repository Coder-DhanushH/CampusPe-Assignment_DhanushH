# Model comparison

All data is synthetic. Selection used the validation split only. Test results had already been seen when the Step 4 changes were designed, so they are not a fully untouched test.
Sources: `reports/model_results.md`, `reports/experiments.md`, `reports/experiment_log.csv`.

| Model | val F1 | test_seen F1 | test_unseen F1 | score MAE (val) |
|---|---|---|---|---|
| Baseline: TF-IDF threshold | 0.484 | 0.487 | 0.309 | 19.7 |
| Logistic Regression, ordinal + rules | 0.953 | 0.941 | 0.940 | 18.2 |
| Random Forest, ordinal + rules | 0.874 | 0.862 | 0.843 | 13.0 |
| HistGradientBoosting, ordinal + rules | 0.970 | 0.954 | 0.940 | 18.7 |
| HistGradientBoosting regressor + rules (depth 4) | 0.978 | 0.980 | 0.958 | 3.8 |
| **Linear regression head + rules (final)** | **0.980** | 0.970 | 0.962 | 3.8 |
| Hand formula (no ML) + rules | 0.981 | 0.981 | 0.960 | 2.9 |

F1 = macro-F1. Recall per class, kappa and confusion matrices are in the source files.

## Why the final model
- Highest validation macro-F1 of the ML options, and score error of about 4 points instead of 18.
- 12 weights, forced into the sensible direction, so adding evidence cannot lower the score.
- The tree regressor did better on test_seen; selection stayed on validation.

## What this does not show
- **The rules do a large share of the work.** The final linear model alone scores 0.80 macro-F1 on val; with the rubric caps it scores 0.98 (`reports/eda_tables.md`).
- **ML does not clearly beat the hand formula**, which created the labels. The final system roughly ties it and is slightly worse on test_seen.
- Nothing here measures real resumes.
