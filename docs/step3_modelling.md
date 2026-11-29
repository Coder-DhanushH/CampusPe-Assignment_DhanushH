> Historical record of an earlier stage. The current design is described in the README and step4 document.

# Step 3: Modelling, validation and experiments

## Setup
- **Inputs:** 15 engineered features (see step 2 doc). **Ordinal target:** two binary classifiers, `p1 = P(label >= Partial)`, `p2 = P(label = Suitable)`, with `p2 = min(p2, p1)`, **score = 50 * (p1 + p2)**. Label = 40/70 thresholds on the final score.
- **Rule layer:** the shared caps from `src/rubric.py` (docs/labelling_rubric.md section 4) are applied to the model's score. We report every model both with and without it.
- **Protocol:** fit on train; hyper-parameters and the final model chosen on **validation only** (macro-F1, tie -> QWK); test sets only reported.
- **Models:** Logistic Regression (scaled), Random Forest, HistGradientBoosting. Tree models use monotone constraints (more verified requirements never lower the score). Small grids: LR C in {0.1,1,10}; RF min_samples_leaf in {1,5,20}; HGB (depth, lr) in {(2,.1),(3,.1),(3,.05)}.
- **Baselines:** (1) TF-IDF cosine with two thresholds tuned on train; (2) hand formula = the labelling rubric applied to parsed data, no noise.
- **Selected:** HistGradientBoosting, depth 3, lr 0.1.

## Results (final system = ML + caps). Full tables: `reports/model_results.md`, every number: `reports/experiment_log.csv`
| Model | val macro-F1 | test_seen | test_unseen (new job categories) |
|---|---|---|---|
| TF-IDF threshold baseline | 0.507 | 0.493 | 0.307 |
| **Hand formula (rubric, no noise)** | **0.977** | **0.981** | **0.958** |
| Logistic Regression | 0.950 | 0.935 | 0.942 |
| Random Forest | 0.835 | 0.837 | 0.837 |
| **HistGradientBoosting (selected)** | 0.964 | 0.963 | 0.945 |
| Noise-free rubric on true structure (reference ceiling) | 0.983 | 0.983 | 0.963 |

Selected model on test_unseen: QWK 0.939, recall Unsuitable 0.958 / Partial 0.917 / Suitable 0.959. Confusion matrices (rows true, cols predicted; Unsuit/Partial/Suit): val [[189,2,0],[17,248,4],[0,0,116]]; test_seen [[201,1,0],[21,227,1],[0,1,124]]; test_unseen [[438,19,0],[46,552,4],[0,9,212]]. The dominant error is Partial predicted as Unsuitable.

### Honest reading
1. **The hand formula beats every ML model**, significantly on both test sets (bootstrap over JDs: HGB minus hand formula = -0.018 [-0.034, -0.002] on test_seen, -0.013 [-0.025, -0.002] on test_unseen). Reason: the labels ARE that formula plus noise, so it is near the noise ceiling. This says the synthetic task is learnable, not that ML is useless. The real comparison happens on the hand-labelled gold set, where the formula's weights are untested assumptions.
2. **ML contributes:** ML without caps reaches 0.953 / 0.952 / 0.941, while the hand formula without caps is only 0.746-0.777, so the model learned the gates from the features. Caps add 0.003-0.012.
3. **TF-IDF alone is a weak baseline** and fails on unseen categories (0.307): word overlap is not suitability.
4. **Score scale:** score MAE vs the rubric score is ~17-19 for ML versus ~3 for the formula. `50*(p1+p2)` saturates near 0 and 100, so it measures confidence in the class, not rubric points. Labels are fine; the number itself is coarse. Improvement to test: a regression head or calibrated blend.
5. **Random Forest fails on Suitable (recall 0.67-0.70)**: its probabilities are under-confident, so `p1+p2` rarely reaches 1.4 (score 70). A calibration problem with this fixed score mapping, not a ranking problem. Fix to test: probability calibration or threshold tuning on validation.
6. Validation differences are small: LR 0.950 vs HGB 0.964 overlap in bootstrap CIs on val.

## Experiments (`python -m src.experiments`, `reports/experiments.md`)
- **Random vs grouped split:** 0.946 vs 0.947 (features + HGB), 0.573 vs 0.566 (raw TF-IDF + RF). **No inflation from JD sharing in this dataset** because every JD has all label types and resumes are unique. Grouping by JD is still the safe design, but it is not what causes a fake 98% here.
- **Checks for a suspiciously high score:** noise ceiling 0.979; honest model 0.947; model with an accidentally leaked `score` column 1.000 (above the ceiling, impossible without leakage); labels shuffled 0.314 (chance). These are our evidence for critical-thinking question 1.
- **Ablations (ML only):** removing mandatory features drops val macro-F1 0.953 -> 0.670; experience -> 0.874 (test_unseen 0.730); education -> 0.912; preferred, evidence_ratio, tfidf_sim: each < 0.01 on val. `n_skills` alone: 0.52 and its removal changes nothing, but it caused the padding problem (below), so it was dropped.
- **Behaviour tests (`python -m src.behaviour`, `tests/test_behaviour.py`):** first run found B1 1/119 violations and B4 padding with irrelevant skills raising score up to +15. Diagnosis: model used `n_skills`. After dropping it: B1 0/119, B2 0/113, B3 name/gender 0/60, B4 mean change 0.48, max +1.4 points, B5 stuffed weak resumes labelled Suitable 0/100, B6 garbage inputs 64/64, B7 inconsistent 0/60.

## Limitations (see also step 2 doc)
All numbers are on synthetic text and parser output; the gold set is the real test. The score scale and RF calibration issues above are unresolved. The final model is trained on train only (validation not merged back).
