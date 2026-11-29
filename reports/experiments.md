Selected model: hgb {'max_depth': 3, 'learning_rate': 0.1}

## A. Random split vs grouped (by JD) split, 5 folds, ML only (no caps)

Pool: 3264 pairs from 204 JDs (train+val). The test sets are NOT used here.

| model | split | macro_f1 | std |
|---|---|---|---|
| 13 engineered features + HGB (ordinal) | random KFold | 0.946 | 0.009 |
| raw TF-IDF text + Random Forest | random KFold | 0.584 | 0.016 |
| 13 engineered features + HGB (ordinal) | grouped by JD | 0.947 | 0.010 |
| raw TF-IDF text + Random Forest | grouped by JD | 0.575 | 0.014 |


Checks for a suspiciously high score:

| check | macro_f1 |
|---|---|
| noise ceiling (noise-free rubric, true structure) | 0.979 |
| honest model (grouped CV) | 0.947 |
| model + accidentally leaked 'score' column | 1.000 |
| labels shuffled in training (must be ~chance) | 0.323 |

Reading: a score clearly ABOVE the noise ceiling suggests leakage; a shuffled-label model far above chance (~0.33) means the pipeline leaks.


## B. Ablations (ML only, no caps; fit on train)

| setup | val macro-F1 | val QWK | test_unseen macro-F1 | test_unseen QWK |
|---|---|---|---|---|
| ALL 13 features (final) | 0.962 | 0.962 | 0.934 | 0.929 |
| final + n_skills (dropped shortcut) | 0.96 | 0.961 | 0.933 | 0.928 |
| final + evidence_ratio (dropped) | 0.956 | 0.956 | 0.938 | 0.933 |
| remove mandatory (4) | 0.621 | 0.637 | 0.655 | 0.63 |
| remove preferred (2) | 0.953 | 0.953 | 0.932 | 0.925 |
| remove experience (3) | 0.867 | 0.877 | 0.699 | 0.733 |
| remove education (3) | 0.916 | 0.925 | 0.91 | 0.911 |
| remove tfidf_sim | 0.957 | 0.958 | 0.928 | 0.923 |
| ONLY n_skills | 0.525 | 0.488 | 0.559 | 0.564 |
| ONLY tfidf_sim | 0.484 | 0.42 | 0.416 | 0.339 |
| ONLY mandatory (4) | 0.815 | 0.845 | 0.808 | 0.827 |


## C. Bootstrap 95% CIs (resampling whole JDs), Step-3 ordinal system (ML + caps) vs hand formula

| split | model | macro_f1 | ci95 |
|---|---|---|---|
| val | hand formula | 0.981 | [0.970, 0.991] |
| val | HGB (selected) | 0.970 | [0.956, 0.982] |
| val | Logistic Regression | 0.952 | [0.932, 0.969] |
| val | difference HGB (selected) - hand formula | -0.011 | [-0.024, +0.001] |
| test_seen | hand formula | 0.981 | [0.970, 0.991] |
| test_seen | HGB (selected) | 0.954 | [0.939, 0.968] |
| test_seen | Logistic Regression | 0.938 | [0.921, 0.954] |
| test_seen | difference HGB (selected) - hand formula | -0.027 | [-0.044, -0.011] |
| test_unseen | hand formula | 0.960 | [0.949, 0.971] |
| test_unseen | HGB (selected) | 0.940 | [0.925, 0.954] |
| test_unseen | Logistic Regression | 0.929 | [0.913, 0.945] |
| test_unseen | difference HGB (selected) - hand formula | -0.020 | [-0.035, -0.005] |

