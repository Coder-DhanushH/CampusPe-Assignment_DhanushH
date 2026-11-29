# Gold set protocol (hand-labelled, never used for training or tuning)

**Goal:** ~80 real-style resume-JD pairs, labelled by humans, used ONLY for final reporting.

1. **Texts:** real public job postings (copy 15-20 from company career pages; keep source URLs), plus resumes you write yourself or friends provide **with consent and names removed**. Mix roles, including some outside the 8 synthetic categories.
2. **Make pairs:** ~4 resumes per JD: one clear fit, one partial, one poor, plus one tricky (stuffed / missing sections).
3. **Label blind:** label BEFORE running the model. Use `docs/labelling_rubric.md` (Suitable / Partially Suitable / Unsuitable).
4. **Double-label 30 pairs:** a friend labels the same 30 independently. Report Cohen's kappa. Disagreements show the noise ceiling.
5. **Freeze it:** commit `data/gold/gold_pairs.csv` once; do not edit after seeing predictions. If you tune on failures, keep a second untouched batch of ~20 fresh pairs.
6. **Report** accuracy, macro-F1 with bootstrap confidence intervals (n=80 is small).

Template: `data/gold/gold_pairs_template.csv`
