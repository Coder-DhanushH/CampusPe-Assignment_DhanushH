# Labelling Rubric (ground truth definition)

Implemented ONCE in `src/rubric.py` and shared by the data generator, the hand-formula baseline and the model's rule layer, so they cannot disagree. A reviewer judges **only what is written in the resume**; anything not written is *unknown*, not *absent*.

## 1. Skill credit (per required skill)
| Evidence in resume | Credit |
|---|---|
| Used in a work-experience bullet | 1.0 |
| Used in a project | 0.8 |
| Only listed in a skills section (a claim, no proof) | 0.4 |
| Not mentioned, but a *related* skill has work/project evidence (Angular for React) | 0.4 |
| Not mentioned, related skill only listed | 0.2 |
| Not mentioned | 0.0 |
"X or Y" requirements take the best credit of the alternatives.

## 2. Component scores (0 to 1)
- **mandatory / preferred** = average skill credit.
- **experience** = min(1, years / required years); unknown years -> 0.5.
- **education** = 1.0 if met; 0.4 one level below; 0 if lower; unknown -> 0.6.
- **R1: a category with NO requirements scores 1.0** (no preferred skills, no minimum years, no degree). Unknown information gets neutral credit ONLY when something is required.

## 3. Score
`score = 100 * (0.55*mandatory + 0.15*preferred + 0.20*experience + 0.10*education)`, plus Gaussian noise (sd 5) when generating labels (reviewer disagreement), clipped to 0-100.

## 4. Caps (applied to the SCORE, so score and label can never contradict)
- mandatory credit < 0.35 -> score capped at **39.9** (Unsuitable).
- **Suitable (>= 70) additionally requires ALL of:**
  1. every mandatory requirement is *mentioned* (one alternative of an "or" group is enough; a related skill does not count),
  2. any required degree is **confirmed met** (unknown or too low blocks Suitable),
  3. experience credit >= 0.7,
  4. mandatory credit >= 0.7 (mentions must be backed by evidence, so listing every skill is not enough).
  If any fails, score is capped at **69.9**.

## 5. Label comes only from the final rounded score
< 40 Unsuitable | 40 - 69.9 Partially Suitable | >= 70 Suitable.

## 6. Meaning of the score
0-39: core requirements unlikely met. 40-69: some requirements met, gaps or unverified items. 70-100: every mandatory requirement mentioned and evidenced, degree and experience confirmed.
**Unknown vs confirmed mismatch:** a skill is never "not met" (not mentioning a skill is not evidence of a gap). "Not met" is only used for experience (dated years below the minimum) and education (degree found, below the requirement).

## 7. Known weaknesses
- Weights, credits and thresholds are my judgement, not learned from hiring outcomes.
- Labels are a function of structured data, so a model can re-learn the formula (see docs/step3_modelling.md: the hand formula beats the models).
- The 4th Suitable gate (mandatory credit >= 0.7) was added after finding that, once empty categories score 1.0, keyword stuffers could reach "Suitable" on JDs with no other requirements.
