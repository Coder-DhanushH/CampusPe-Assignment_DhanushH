# Step 4: Error analysis, diagnostics and measured improvements

Reproduce: `python -m src.improve` then `python -m src.behaviour` then `python -m src.error_analysis`. Full tables: `reports/error_analysis.md`, `reports/error_cases.md`; every number: `reports/experiment_log.csv`.

## 1. Summary: what changed and what it bought (all on synthetic data)
| | Step-3 system (50 x (p1+p2)) | Final system (linear regression head) |
|---|---|---|
| macro-F1 val / test_seen / test_unseen / fresh seed-43 | 0.970 / 0.954 / 0.940 / 0.947 | **0.980 / 0.970 / 0.962 / 0.966** |
| score error vs rubric score (MAE, points) | 17 to 19 | **3.8 to 4.1** |
| errors on the pooled 2,432 val+test pairs | 131 (5.4%) | **87 (3.6%)** |
| genuine model errors | 82 | **15** |
| hand formula for reference (macro-F1) | 0.981 / 0.981 / 0.960 / 0.967 | |

Paired bootstrap over JDs, final minus Step-3: +0.010 [0.000, +0.022] val, +0.015 [+0.003, +0.029] test_seen, +0.022 [+0.008, +0.036] test_unseen. Final minus hand formula: -0.001 [-0.007, +0.005], -0.011 [-0.023, -0.002], +0.002 [-0.002, +0.006]. **The final system ties the hand formula except slightly below it on test_seen.** The big, unambiguous gain is the meaning of the score (error 18 -> 4 points).

## 2. Why are the remaining errors wrong? (decomposition)
Each error is assigned a cause by comparing three labels: the noisy label, the noise-free rubric on the TRUE structure, and the rubric on the PARSED data.
| Cause | Step-3 system | Final | Meaning |
|---|---|---|---|
| Label noise | 49 | **61 (70%)** | even the noise-free rubric on the true structure disagrees with the label: irreducible for any model |
| Parse ambiguity | 0 | 11 | the text cannot show the true structure (all 11: experience stated nowhere, see case 6) |
| Model error | 82 | **15** | the formula is right and the model is wrong: the only part a better model can fix |
69% of final errors have a true score within 5 points of a label threshold (label noise sd is 5). Direction: 39 Partial -> Unsuitable, 35 Unsuitable -> Partial, 11 Suitable -> Partial, 2 Partial -> Suitable. The Step-3 bias (Partial pushed to Unsuitable) is gone: recall is Unsuitable 0.954, Partial 0.959, Suitable 0.996 (Step 3: 0.986 / 0.911 / 0.959).

## 3. Where does it fail?
| Profile | error rate | | Job category | error rate |
|---|---|---|---|---|
| unrelated | 0.0% | | frontend | 1.0% |
| weak | 1.0% | | data_science, devops | 2.1% |
| near_miss | 0.5% | | backend, data_analyst, qa | 3.6% |
| strong | 1.5% | | mobile (unseen) | 4.1% |
| too_junior | 2.9% | | cybersecurity (unseen) | 4.7% |
| sparse (missing sections) | 3.4% | | | |
| partial | 4.0% | | seen categories overall | 2.7% |
| **stuffer** | **21.5%** | | unseen categories overall | 4.4% |
- **Stuffers fail most (40 errors), but 28 of those are label noise.** A stuffer lists every skill (mandatory credit 0.4) so its true score sits right on the 40 boundary; the system is not being fooled, the label is a coin flip. Behaviour test B5 confirms stuffed weak resumes are never Suitable (0/100).
- **Unseen job categories: 4.4% vs 2.7%.** The gap is mostly label noise (43 of 56 unseen-category errors), plus a few model errors.
- **Missing information:** complete 3.6%, experience hidden 2.8%, experience + education hidden 6.1%. Unknown-experience rows have an 11.5% error rate vs 2.9% for known experience, caused by the parse ambiguity in case 6.
- **Text style:** A 2.9%, B 1.3%, C (new wording) 4.0%; the C figure is confounded with the unseen categories.

## 4. Overfitting and underfitting
| | train | val | test_seen | test_unseen |
|---|---|---|---|---|
| macro-F1 | 0.972 | 0.980 | 0.970 | 0.962 |
| score MAE | 4.02 | 3.80 | 4.10 | 3.93 |
- **No overfitting:** validation is as good as or better than training; a tree-depth sweep (1 to 6) shows train-minus-val gap of -0.007 to -0.005 at every depth, and more capacity does not help.
- **No meaningful underfitting:** training macro-F1 0.972 is close to the 0.983 noise-free ceiling; the remaining gap is label noise. Learning curve of the final linear scorer: validation F1 0.979 (16 training JDs), 0.978 (42), 0.980 (84), 0.980 (168): already flat at 16 JDs, so more synthetic data would not help (a linear model with 12 weights needs very little data).
- **Generalisation:** drop of 0.018 from val to test_unseen (new categories), within the label-noise band; the rubric features do not depend on the job category.

## 5. Case studies (the clearest failures; evidence in `reports/error_cases.md`)
1. **backend_039_09 (model error).** True Unsuitable (30.7). Candidate has 2 of 3 requirements proven in projects but 0 years against 2 required. Noise-free rubric says 39.3 (Unsuitable); the model says 42.8 (Partial). Cause: regression error of about 3.5 points exactly at the 40 threshold. Typical model error; mean absolute error is about 4 points so a few cases cross the line. Fix: none cheap; this is the model's accuracy limit.
2. **frontend_031_04 and qa_039_12 (model error, stuffers).** Candidates list all mandatory skills (no proof), 0 years vs 6 required, master degree not met. Formula 41.0 (Partial), model 36.0 (Unsuitable); the noisy label was 45. Likely cause (not separately verified): the linear weights for "listed" credit and the education gap are smoother than the rubric's piecewise credits, giving a 5-point difference. The tree scorer, which can represent piecewise credits, was tested and was not better on validation, so the linear model was kept.
3. **cybersecurity_023_12 and backend_028_09 (label noise).** Stuffers whose noise-free score (44.7 and 38.0) is within 5 points of 40; the noisy label landed on the other side (39.9 and 40.7). The model agrees with the noise-free rubric. Not fixable, and a signal that borderline labels should be treated as uncertain; recommendation: report the confidence band near thresholds (see section 7).
4. **cybersecurity_000_11 and backend_028_14 (parse ambiguity).** True years 0 (a fresher), but the resume states experience nowhere (no experience section, no summary). The parser must report **unknown**, which gets neutral credit 0.5 vs the true 0, so the formula on parsed data gives 48 where the truth is 38. Cause: a fresher with no experience statement is textually identical to a resume that hides its experience. Not fixable by text; the output correctly says "experience unknown". This is why all 11 parse-ambiguity errors are the same type.

## 6. Improvements tried, each with a measured verdict
| # | Hypothesis from the error analysis | Test | Verdict |
|---|---|---|---|
| H1 | 40/70 on 50 x (p1+p2) means "p1 >= 0.8": re-map the score with tuned knots | knots tuned on train out-of-fold: 26 and 31-55 | **Rejected.** Raw scores above the 2nd knot become 70+, so the caps do all the Suitable work and the score loses meaning; Unsuitable recall on unseen categories fell (0.982 -> 0.945) |
| H2 | the saturating score is the problem: regress the rubric score directly | chosen on validation | **Adopted.** error 131 -> 87, MAE 18 -> 4 |
| H3 | `tfidf_sim` acts as a resume-length proxy (later check: correlation with length is -0.035, so this hypothesis was wrong) | with vs without, on val/test/fresh | Dropped: learned weight 0.00 in the linear model, tie on validation, so the simpler model wins |
| H4 | tree models fit a weighted sum badly at rare corners; try a linear head | linear (weights forced into the sensible direction) vs HGB, on validation | **Adopted:** val 0.980 vs 0.978, test_unseen 0.962 vs 0.959, fully readable weights |
| P1 | job-title words are read as skills ("Machine Learning Engineer") | parser precision | **Adopted:** resume skill precision 0.983 -> 1.000 (0.999 on fresh data), recall unchanged |
| P2 | a name changes the score (B3: 3 of 60 cases) | strip name/email/phone before TF-IDF | **Adopted:** 3/60 -> 0/60 |
| P3 | partition features (met/listed/related) let "listed -> proven" lower the score (B1: 2 of 119) | cumulative features (verified, mentioned, signal), all constrained increasing, drop `evidence_ratio` | **Adopted:** B1 0/119, B1b 0/90, padding change 0.00; accuracy cost within noise |
| W1 | unknown-experience rows are rare: up-weight them x4 | exploratory run on an earlier feature set: error on those rows 13.5% -> 12.0%, total errors 92 -> 93 | **Rejected:** negligible |

The learned linear weights (score points) next to the rubric: intercept 2.7; mandatory verified 27.1 + mentioned 10.4 + any-signal 13.8 (rubric: 55 for mandatory); preferred 5.9 + 3.9 (rubric 15); experience ratio 20.5 (rubric **20**); education met 5.9 and gap -0.7 (rubric 10). The model recovered the rubric from noisy labels.

## 7. Remaining weaknesses and measurable next steps
1. **Real text has not been tested.** The error taxonomy needs generator ground truth, which real data lacks. Next: measure the parse-ambiguity share on the hand-labelled gold set (target: parser skill precision and recall above 0.9 on real resumes).
2. **Label noise sets a ceiling of about 0.98.** Next: report confidence near thresholds (a score within 5 points of 40 or 70 flagged "borderline"); measurable by the share of errors captured inside the band (69% of errors lie within 5 points).
3. **Fresher vs hidden experience.** Next: ask for experience when unknown (a UI prompt), not a model change.
4. **The synthetic label rule favours "listed" credit** (stuffers are 21.5% error, mostly noise). If the gold set shows reviewers treat unproven claims as worth less than 0.4, change the rubric credit, then re-measure stuffer error.
5. Improvements here were chosen on synthetic validation data and confirmed on test and an independent seed; none has been confirmed on real data.
