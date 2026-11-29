# Statistical findings

Data: synthetic pairs (see `docs/data_card.md`). Correlations use the train split. Numbers come from `python -m src.eda` (`reports/eda_tables.md`). These patterns describe my generator and rubric, not real hiring.

## 1. Proven skills track the score better than mentioned skills
Correlation with the rubric score: verified mandatory skills 0.85, merely mentioned 0.77, experience ratio 0.48, preferred 0.45, education 0.18.
**Action:** features separate verified, mentioned and related evidence. The ordering partly follows from the rubric weights, so it is not independent proof.

![correlations](figures/f1_correlations.png)

## 2. TF-IDF similarity cannot separate Partial from Suitable
Mean similarity: Unsuitable 0.053, Partial 0.101, Suitable 0.105 (correlation 0.41).
**Action:** TF-IDF is only the baseline; it is not a feature of the final scorer.

![tfidf by label](figures/f2_tfidf_by_label.png)

## 3. TF-IDF similarity shifts on unseen job categories
Mean similarity is 0.084 on train and 0.251 on test_unseen. The baseline thresholds, set on seen data, then break: macro-F1 falls from 0.48 (val) to 0.31, with Unsuitable and Partial mostly lost.
A likely cause is that unfamiliar words are dropped by the train vocabulary, which changes the normalised similarity (not tested separately).
**Action:** rely on requirement-level features. A similar shift is a useful drift signal after deployment.

![tfidf shift](figures/f3_tfidf_shift.png)

## 4. Keyword stuffers look perfect if only mentions are counted
Stuffers mention 100% of mandatory skills but prove 0%. They also have the highest mean TF-IDF similarity (0.15, strong candidates 0.10).
**Action:** evidence levels plus a rule that Suitable needs mandatory credit of at least 0.7. In the behaviour test, 0 of 100 stuffed weak resumes are Suitable.

![mentioned vs proven](figures/f4_mentioned_vs_proven.png)

## 5. Misleading relationship: longer resumes score higher
Resume length correlates 0.49 with the score, and skill count 0.52. Neither is a job requirement; it comes from how the generator writes stronger candidates.
An earlier model used skill count, and padding a resume raised its score by up to 15 points.
**Action:** skill count and length are not features; the final padding test changes the score by 0.00.

![length vs score](figures/f5_length_vs_score.png)

## 6. Missing information makes errors much more likely
Error rate is 11.5% (22 of 192) when experience is unknown and 2.9% (65 of 2,240) otherwise. A fresher who writes nothing about experience looks the same as someone who hid it.
**Action:** report "unknown" and never "not met"; ask the candidate for experience.

![errors by missing information](figures/f6_error_by_missing.png)
