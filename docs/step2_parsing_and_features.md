> Historical record of an earlier stage. The current design is described in the README and step4 document.

# Step 2: Parsing and feature engineering

## Pipeline
`text -> clean -> sections -> skills (+evidence) / years / education -> requirement check (met | not_met | unknown) -> 15 features`

| Module | Job |
|---|---|
| `src/skill_extractor.py` | Exact alias matching, word-boundary guard, longest match wins, case rules |
| `src/sections.py` | Header-based section split (v1 headings, v2 adds synonyms) |
| `src/resume_parser.py` | Skills with evidence (work / project / listed), dated experience (overlaps merged), education |
| `src/jd_parser.py` | Mandatory vs preferred by cue words, "X or Y" groups, min years, degree requirement |
| `src/features.py` | Status checks + 15 pair features |
| `src/build_features.py` | Feature table; TF-IDF fitted on TRAIN only |
| `src/eval_parser.py` | Scores parsers vs generator ground truth, appends to `reports/experiment_log.csv` |

## Status definitions (missing info vs confirmed mismatch)
- **Skills:** `met` = used in work/project. `unknown` = only listed (claim without proof) OR not found. **A skill is never `not_met`**: not mentioning a skill is not evidence of a gap. The explanation says "not found in the resume (unconfirmed, not a confirmed mismatch)", plus "related skill present" if relevant.
- **Experience:** `met`; `not_met` only when dated years were found and are below the minimum; `unknown` when years cannot be found.
- **Education:** `met`; `not_met` only when a degree was found below the requirement; `unknown` when no degree is found.
(Earlier versions marked an absent skill `not_met` in "detailed" resumes; that was wrong and was removed.)

## Experiment results (parser accuracy vs ground truth)
| Metric | v1 on style A/B | v1 on unseen style C | v2 on style C | v2 on fresh seed-43 style C |
|---|---|---|---|---|
| JD mandatory skills exact | 1.00 | **0.00** | 1.00 | 1.00 |
| JD preferred skills exact | 1.00 | **0.00** | 1.00 | 1.00 |
| Evidence-level accuracy | 0.99 | **0.64** | 1.00 | 1.00 |
| Resume skill precision | 0.97 | 0.97 | 0.98 | 0.98 |
(Full rows in `reports/experiment_log.csv`.)

### What went wrong and what fixed it
1. **v1 failed on unseen wording** (cue words "Essential/Desirable", headings "Career/Selected Work"). Cause: vocabulary seen only in styles A/B. Fix: standard synonym lists (v2). Re-checked on a fresh independent draw.
2. **Job titles read as skills** ("Java Developer", "Machine Learning Engineer | Acme | dates"). Cause: any skill name in the text counted. Fix: ignore skills outside cued JD sections; ignore resume job-header lines.

## Caveats (be honest in the interview)
- ~100% parser accuracy is measured on text from my own generator; real resumes will be worse. The gold set is the real test.
- v2 was designed after seeing v1 fail on style C, so style C is no longer fully "unseen" for the parser.
- A fresher with no experience section and no summary is indistinguishable from a hidden-experience resume; both become `unknown`.
- Unlabelled JDs (no cue words) treat every skill as mandatory, including a skill named only in the title.
- `n_skills` correlates 0.51 with the label: probably a generator shortcut, to be examined in EDA/ablation.

## Features (15) and the n_skills decision
mand_met, mand_listed, mand_related, mand_absent, no_mandatory_parsed, pref_met, pref_listed, evidence_ratio, exp_ratio, exp_unknown, exp_gap_years, edu_met, edu_unknown, edu_gap, tfidf_sim. Categories with no requirements give `*_met = 1.0`.
`n_skills` (count of skills in the resume) was a 16th feature but was **dropped**: padding a resume with irrelevant skills raised the score by up to 15 points (behaviour test B4), and one B1 violation also traced to it. Removal cost nothing on validation (0.955 -> 0.953). It remains as the diagnostic column `d_n_skills`.
