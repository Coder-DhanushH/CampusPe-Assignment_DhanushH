# Critical-thinking answers

All evidence is from synthetic data.

## 1. How would you verify whether a model reporting 98% accuracy is reliable?
I would assume something is wrong until checked. My own system is near 0.98, so this matters.
- **Leakage:** split by job description, check no JD or resume text is shared, and inspect features. Adding the score column on purpose gives macro-F1 1.000, which shows what leakage looks like.
- **Shuffled labels:** training on shuffled labels gives about 0.32, close to chance.
- **Ceiling:** the noise-free rubric on true facts scores about 0.98. A model clearly above that would be suspicious.
- **Split strategy:** random and grouped cross-validation gave 0.946 and 0.947, so JD sharing did not inflate this data.
- **Simple comparison:** the hand formula matches the model, so 0.98 mostly means the model recovered my labelling rule.
- **Independent data:** hand-labelled realistic pairs, labelled before seeing predictions. I have not completed this step, so real-world reliability is unverified.

## 2. How would you identify the root cause of incorrect predictions?
Compare three labels for each error: the noisy label, the rubric on the true facts, and the rubric on parsed facts. This separates label noise, parsing failure and model error.
For the final system's 87 errors on 2,432 pairs: 61 label noise, 11 parse ambiguity, 15 model error. Then I inspect the features and parsed fields of single cases (`reports/error_cases.md`). Real data has no true facts, so there I would check the parser output by hand first.

## 3. How would you improve performance without collecting additional data?
Fix what the errors point to, one measured change at a time.
- Regressing the score directly cut errors from 131 to 87 and score error from about 18 to 4 points.
- Ignoring job-title words as skills raised skill precision from 0.98 to about 1.00.
- Cumulative features removed 2 monotonicity violations.
- Rejected: re-mapping thresholds, and up-weighting unknown-experience rows.
More synthetic data would not help: validation F1 is flat from 16 training JDs upward.

## 4. How would your solution handle unseen skills, job roles and candidate profiles?
- **Unseen roles:** features describe requirement coverage, not the category. Mobile and cybersecurity were held out: macro-F1 0.962 against 0.980 on val. Their wording and skills still come from my generator and dictionary.
- **Unseen skills:** the dictionary cannot recognise them. A rule reads such requirement lines and matches their words literally. They can never lead to Suitable on word matching alone, and confidence is "low". Before this rule, a clerk applying for an ICU nurse job scored 90.2, Suitable.
- **Unreadable or empty input:** reported as not assessed.
- **Sparse profiles:** missing facts are "unknown", not mismatches.
This is a safety behaviour, not understanding: synonyms of unseen skills are missed.

## 5. How would you monitor performance and detect degradation after deployment?
This is a plan; none of it is deployed.
- **Per request:** log score, label, confidence, warnings and unknown fields, without personal data.
- **Weekly drift signals:** share of low-confidence and not-assessed results, unrecognised requirement lines, unknown experience or education, and the score distribution. TF-IDF similarity moved from 0.084 to 0.251 on unseen categories, so it is a cheap shift signal.
- **Outcomes:** have recruiters label a random sample, plus all borderline cases, and track macro-F1 and per-class recall by job category.
- **Alerts and response:** alert when a signal moves beyond its normal range, update the dictionary or parser, re-run the tests, and retrain only on reviewed labels.
- **Fairness:** repeat name and gender swap tests, and compare outcomes across groups where lawful data exists.

## 6. Three most significant limitations, and how to address them
1. **Labels come from my own rubric.** The hand formula ties the model (val 0.981 against 0.980), and the linear model without rule caps reaches only 0.80. *Address:* independent human labels on realistic pairs, then revisit weights and caps.
2. **Rule-based parsing with a dictionary of about 80 skills.** The first parser scored 0% on mandatory/preferred parsing for new wording; near-100% results are on my own generator's text. Unfamiliar fields rely on literal matching. *Address:* measure the parser on real, consented resumes; add a skills taxonomy and section-aware embeddings; compare on an independent hand-labelled set.
3. **Missing information and borderline cases.** Error rate is 11.5% with unknown experience against 2.9% otherwise, and 69% of errors lie within 5 points of a threshold. *Address:* ask for missing facts, flag borderline scores for manual review, and measure errors caught by that flag.
