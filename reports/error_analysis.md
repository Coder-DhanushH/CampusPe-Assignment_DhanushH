# Error analysis of the final system

Pooled over validation + test_seen + test_unseen: 2432 pairs. Final system = regression head + caps + 40/70 thresholds.

## 1. Why are the errors wrong?

| system | errors | error_rate | label_noise | parse_ambiguity | model_error |
|---|---|---|---|---|---|
| Step-3 system (50*(p1+p2)) | 131 | 5.4% | 49 | 0 | 82 |
| Final system (regression head) | 87 | 3.6% | 61 | 11 | 15 |

`label noise` = even the noise-free rubric on the true structure gets the label wrong (irreducible for any model); `parse ambiguity` = the rubric applied to parsed data disagrees with the true structure; `model error` = the formula is right and the model is wrong (the only part a better model can fix).

Direction of the final system's errors (rows true, columns predicted):

```
final_label         Partially Suitable  Suitable  Unsuitable
label                                                       
Partially Suitable                   0        11          35
Suitable                             2         0           0
Unsuitable                          39         0           0
```

69% of the final system's errors have a true score within 5 points of a label threshold (noise sd is 5), so most errors are borderline cases.

## 2. Where does it fail?

**Profile (candidate archetype)**

| archetype | pairs | errors | error_rate | s0_error_rate | noise_errors | model_errors |
|---|---|---|---|---|---|---|
| near_miss | 198 | 1 | 0.5% | 3.0% | 1 | 0 |
| partial | 479 | 19 | 4.0% | 5.0% | 11 | 4 |
| sparse | 261 | 9 | 3.4% | 8.0% | 7 | 2 |
| strong | 519 | 8 | 1.5% | 3.9% | 6 | 2 |
| stuffer | 186 | 40 | 21.5% | 24.7% | 28 | 6 |
| too_junior | 243 | 7 | 2.9% | 4.5% | 6 | 1 |
| unrelated | 241 | 0 | 0.0% | 0.0% | 0 | 0 |
| weak | 305 | 3 | 1.0% | 1.0% | 2 | 0 |

**Job category (mobile and cybersecurity were never seen)**

| category | pairs | errors | error_rate | s0_error_rate | noise_errors | model_errors |
|---|---|---|---|---|---|---|
| backend | 192 | 7 | 3.6% | 5.2% | 3 | 3 |
| cybersecurity | 640 | 30 | 4.7% | 5.9% | 25 | 1 |
| data_analyst | 192 | 7 | 3.6% | 2.6% | 6 | 0 |
| data_science | 192 | 4 | 2.1% | 4.7% | 2 | 1 |
| devops | 192 | 4 | 2.1% | 4.7% | 3 | 1 |
| frontend | 192 | 2 | 1.0% | 2.6% | 1 | 1 |
| mobile | 640 | 26 | 4.1% | 7.0% | 18 | 4 |
| qa | 192 | 7 | 3.6% | 5.2% | 3 | 4 |

**Resume text style (A/B seen in training, C new)**

| resume_style | pairs | errors | error_rate | s0_error_rate | noise_errors | model_errors |
|---|---|---|---|---|---|---|
| A | 272 | 8 | 2.9% | 5.1% | 6 | 2 |
| B | 304 | 4 | 1.3% | 1.6% | 3 | 0 |
| C | 1856 | 75 | 4.0% | 6.0% | 52 | 13 |

**Missing information**

| missing_info | pairs | errors | error_rate |
|---|---|---|---|
| complete | 2171 | 78 | 3.6% |
| education hidden | 75 | 0 | 0.0% |
| experience + education hidden | 114 | 7 | 6.1% |
| experience hidden | 72 | 2 | 2.8% |

**Recall per true class** (final vs the Step-3 system)

| true_label | pairs | recall | s0_recall |
|---|---|---|---|
| Unsuitable | 850 | 0.954 | 0.986 |
| Partially Suitable | 1120 | 0.959 | 0.911 |
| Suitable | 462 | 0.996 | 0.959 |

## 3. Overfitting and underfitting

Final model, same metrics on seen and unseen data:

| split | macro_f1 | qwk | score_mae |
|---|---|---|---|
| train | 0.972 | 0.972 | 4.02 |
| val | 0.980 | 0.980 | 3.80 |
| test_seen | 0.970 | 0.970 | 4.10 |
| test_unseen | 0.962 | 0.956 | 3.93 |

Model capacity sweep with tree models (depth 1 = very simple, 6 = very flexible); the selected linear model is simpler than depth 1:

| max_depth | train_f1 | val_f1 | gap | train_mae | val_mae |
|---|---|---|---|---|---|
| 1 | 0.970 | 0.977 | -0.007 | 4.05 | 3.95 |
| 2 | 0.970 | 0.975 | -0.005 | 3.90 | 3.93 |
| 3 | 0.971 | 0.977 | -0.006 | 3.83 | 3.86 |
| 4 | 0.972 | 0.978 | -0.006 | 3.77 | 3.79 |
| 6 | 0.972 | 0.978 | -0.006 | 3.74 | 3.76 |

Learning curve (training on a fraction of the training JDs, mean of 3 draws):

| train_JDs | train_f1 | val_f1 | train_mae | val_mae |
|---|---|---|---|---|
| 16 | 0.979 | 0.979 | 3.73 | 4.18 |
| 42 | 0.971 | 0.978 | 4.05 | 3.89 |
| 84 | 0.972 | 0.980 | 4.03 | 3.79 |
| 168 | 0.972 | 0.980 | 4.02 | 3.80 |

