# CampusPe Candidate-Job Match

Takes a resume and a job description (plain text) and returns a 0-100 matching score, a label (Suitable / Partially Suitable / Unsuitable), matched skills, missing mandatory requirements, experience and qualification assessment, and an explanation.

**All training and evaluation data is synthetic. Performance on real resumes is not established.**

## Setup
Python 3.10 or newer, run from the project root.
```
python -m venv venv
venv\Scripts\activate            # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```
A trained model is in `models/`. If loading it gives a version warning or error, retrain (below).

## Run
```
streamlit run app/streamlit_app.py          # UI: PDF upload or pasted text
python -m src.predict resume.txt job.txt    # command line, prints JSON
python -m pytest -q                         # tests
```
```python
from src.predict import predict
result = predict(resume_text, job_description_text)   # JSON-serialisable dict
```

## Retrain and reproduce
```
python -m src.generate_data
python -m src.generate_data --seed 43 --out data/synthetic/pairs_fresh.csv
python -m src.verify_data
python -m src.eval_parser --version v2
python -m src.build_features
python -m src.train
python -m src.experiments
python -m src.improve
python -m src.behaviour
python -m src.error_analysis
python -m src.eda
```

## How it works
1. Parse both texts: sections, skills (exact alias matching), evidence level (work / project / listed), experience, education, mandatory vs preferred.
2. Mark each requirement `met`, `not_met` or `unknown`.
3. A linear regression with sign-constrained weights predicts the score from 12 features.
4. Rubric rules cap the score (for example, no Suitable without every mandatory skill mentioned).
5. A safety rule handles requirements outside the skill dictionary.

## Score meaning
| Score | Label | Meaning |
|---|---|---|
| 0-39 | Unsuitable | Weak evidence for core requirements |
| 40-69 | Partially Suitable | Some requirements met, with gaps or unverified items |
| 70-100 | Suitable | Evidence for every mandatory requirement |

The score is not a hiring probability. A perfect match scores about 90.
- `unknown` = the resume does not let us confirm it. A skill that is not mentioned is always unknown.
- `not_met` = confirmed gap: dated experience below the minimum, or a lower degree than required.
- `assessed: false` = empty or unreadable input. Score 0 and "Unsuitable" are placeholders only.
- `confidence`: `low` (parser warnings), `borderline` (within 5 points of a threshold), `normal`, or `none`.

## Results (synthetic data)
| Split | macro-F1 | score MAE |
|---|---|---|
| validation | 0.980 | 3.8 |
| test, new job descriptions | 0.970 | 4.1 |
| test, unseen categories | 0.962 | 3.9 |

The hand-written formula that generated the labels performs about the same. See `reports/model_comparison.md`.

## Deliverables
| Requirement | File |
|---|---|
| Dataset method, labels, biases | `docs/data_card.md`, `docs/labelling_rubric.md`, `src/generate_data.py` |
| Statistical findings with plots | `reports/findings.md` |
| Preprocessing and features | `docs/step2_parsing_and_features.md`, `src/features.py` |
| Model comparison | `reports/model_comparison.md` |
| Experiment log | `reports/experiment_log.csv`, `reports/experiments.md` |
| Error analysis | `docs/step4_error_analysis.md`, `reports/error_cases.md` |
| Critical thinking | `reports/critical_thinking.md` |

`docs/step2_*`, `docs/step3_*` and `reports/experiments.md` record earlier stages. Their ablations and bootstrap refer to the ordinal models, not the final linear scorer.

## Assumptions
- English text. Experience is counted from dated ranges or a stated number of years, up to today.
- Rubric weights (mandatory 55, experience 20, preferred 15, education 10) and thresholds are my judgement.
- Without cue words in a job description, every recognised skill is treated as mandatory.

## Limitations
- **No hand-labelled evaluation was completed.** A protocol is in `docs/gold_set_protocol.md`, but it was not run. Notes about a "gold set" in `docs/` describe planned work.
- Synthetic data and rubric-based labels; no validated real-world accuracy.
- About 80 technical skills. Other requirements are matched by words only and cannot confirm suitability.
- The rule caps carry much of the accuracy (model alone: 0.80 macro-F1 on validation).
- Multi-column or scanned PDFs may be read badly or not at all.
- Unusual date formats or headings can be missed.
- Synonyms outside the dictionary, negations ("no experience with Java") and skill depth are not understood.
- Not suitable for automated hiring decisions without human review.

## AI usage disclosure
Claude (an AI assistant) was used: planning, most of the source code and tests, the synthetic data generator, analysis scripts, plots and documentation drafts, including the critical-thinking answers.
My part: directing the work and running the pipeline.
