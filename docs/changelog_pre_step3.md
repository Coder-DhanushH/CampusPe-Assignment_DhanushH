# What changed before Step 3

1. **Absent skill = unknown** (never `not_met`). `src/features.py`: `check_group` no longer uses a "sufficient resume" test. `not_met` remains only for experience and education with evidence of a gap.
2. **Rules audited and fixed** (new shared module `src/rubric.py`; the generator, hand formula and rule layer all call it):
   - Suitable now requires every mandatory skill mentioned (one "or" alternative is enough), required education confirmed met, experience >= 0.7, and mandatory credit >= 0.7. Before: only `mand >= 0.7 and exp >= 0.7`, no education check.
   - Score and label can never contradict: caps act on the score, the label is derived only from the final rounded score. Before: score was clipped into a band after the label was chosen (a 39.9 score could be forced to 39.0).
   - A category with no requirements scores 1.0. Before: no preferred skills scored 0.0, and unknown candidate years scored 0.5 even when the JD required no experience. The generator now also produces JDs with no preferred skills (13%).
3. **Reproducibility bug found earlier** (set iteration order) stays fixed; verified with three hash seeds.
4. Regenerated data and features; `verify_data` now checks every rule on every row; tests went from 13 to 38.
5. **n_skills dropped** after behaviour tests (Step 3).
6. Parser log moved to `reports/parser_log.csv`; `reports/experiment_log.csv` now holds model experiments.
