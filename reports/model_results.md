Selected on validation only: **hgb** {"max_depth": 3, "learning_rate": 0.1}

### val

| model | rules | macro_f1 | qwk | accuracy | recall_unsuitable | recall_partial | recall_suitable | score_mae |
|---|---|---|---|---|---|---|---|---|
| baseline: TF-IDF threshold | no | 0.484 | 0.444 | 0.49 | 0.696 | 0.361 | 0.448 | 19.673 |
| baseline: hand formula (rubric weights, no noise) | yes | 0.981 | 0.982 | 0.981 | 0.974 | 0.978 | 1.0 | 2.937 |
| baseline: hand formula, no caps | no | 0.749 | 0.773 | 0.743 | 0.665 | 0.688 | 1.0 | 4.78 |
| reference: noise-free rubric on TRUE structure | yes | 0.983 | 0.983 | 0.983 | 0.979 | 0.978 | 1.0 | 2.848 |
| Logistic Regression (ordinal) | yes | 0.953 | 0.95 | 0.946 | 0.995 | 0.888 | 1.0 | 18.224 |
| Logistic Regression (ordinal), ML only | no | 0.944 | 0.944 | 0.939 | 0.995 | 0.874 | 1.0 | 18.296 |
| Random Forest (ordinal) | yes | 0.874 | 0.881 | 0.885 | 0.942 | 0.929 | 0.69 | 13.011 |
| Random Forest (ordinal), ML only | no | 0.856 | 0.868 | 0.87 | 0.942 | 0.896 | 0.69 | 13.067 |
| HistGradientBoosting (ordinal) | yes | 0.97 | 0.969 | 0.967 | 0.99 | 0.937 | 1.0 | 18.731 |
| HistGradientBoosting (ordinal), ML only | no | 0.962 | 0.962 | 0.96 | 0.99 | 0.922 | 1.0 | 18.813 |

### test_seen

| model | rules | macro_f1 | qwk | accuracy | recall_unsuitable | recall_partial | recall_suitable | score_mae |
|---|---|---|---|---|---|---|---|---|
| baseline: TF-IDF threshold | no | 0.487 | 0.462 | 0.477 | 0.53 | 0.305 | 0.736 | 19.913 |
| baseline: hand formula (rubric weights, no noise) | yes | 0.981 | 0.981 | 0.979 | 0.975 | 0.972 | 1.0 | 3.254 |
| baseline: hand formula, no caps | no | 0.78 | 0.808 | 0.774 | 0.703 | 0.719 | 1.0 | 4.698 |
| reference: noise-free rubric on TRUE structure | yes | 0.983 | 0.983 | 0.981 | 0.985 | 0.968 | 1.0 | 3.127 |
| Logistic Regression (ordinal) | yes | 0.941 | 0.942 | 0.934 | 0.98 | 0.876 | 0.976 | 17.648 |
| Logistic Regression (ordinal), ML only | no | 0.929 | 0.933 | 0.924 | 0.975 | 0.855 | 0.976 | 17.745 |
| Random Forest (ordinal) | yes | 0.862 | 0.873 | 0.868 | 0.95 | 0.884 | 0.704 | 13.049 |
| Random Forest (ordinal), ML only | no | 0.851 | 0.864 | 0.858 | 0.941 | 0.867 | 0.704 | 13.094 |
| HistGradientBoosting (ordinal) | yes | 0.954 | 0.955 | 0.95 | 0.99 | 0.908 | 0.968 | 18.543 |
| HistGradientBoosting (ordinal), ML only | no | 0.945 | 0.948 | 0.941 | 0.985 | 0.892 | 0.968 | 18.681 |

### test_unseen

| model | rules | macro_f1 | qwk | accuracy | recall_unsuitable | recall_partial | recall_suitable | score_mae |
|---|---|---|---|---|---|---|---|---|
| baseline: TF-IDF threshold | no | 0.309 | 0.278 | 0.315 | 0.37 | 0.023 | 0.995 | 33.924 |
| baseline: hand formula (rubric weights, no noise) | yes | 0.96 | 0.954 | 0.955 | 0.937 | 0.953 | 0.995 | 3.31 |
| baseline: hand formula, no caps | no | 0.763 | 0.78 | 0.761 | 0.696 | 0.724 | 0.995 | 4.701 |
| reference: noise-free rubric on TRUE structure | yes | 0.963 | 0.958 | 0.958 | 0.954 | 0.947 | 0.995 | 3.106 |
| Logistic Regression (ordinal) | yes | 0.94 | 0.933 | 0.934 | 0.947 | 0.92 | 0.941 | 16.063 |
| Logistic Regression (ordinal), ML only | no | 0.932 | 0.926 | 0.927 | 0.941 | 0.91 | 0.941 | 16.092 |
| Random Forest (ordinal) | yes | 0.843 | 0.852 | 0.866 | 0.926 | 0.915 | 0.606 | 12.034 |
| Random Forest (ordinal), ML only | no | 0.83 | 0.842 | 0.855 | 0.919 | 0.897 | 0.606 | 12.055 |
| HistGradientBoosting (ordinal) | yes | 0.94 | 0.935 | 0.935 | 0.982 | 0.9 | 0.932 | 17.414 |
| HistGradientBoosting (ordinal), ML only | no | 0.934 | 0.929 | 0.929 | 0.969 | 0.897 | 0.932 | 17.452 |

