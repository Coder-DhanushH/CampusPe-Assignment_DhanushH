"""
Text -> (score, label) using the SAVED model. Step 5 wraps this into predict() with explanations.

  resume text + JD text -> parse -> 13 features -> regression head -> raw score (0-100)
                        -> rule layer (caps) -> final score -> label (40 / 70 thresholds)
  (ordinal classifiers p1, p2 are reported as class probabilities only)
"""
from pathlib import Path

import joblib
import pandas as pd

from src import rubric
from src.features import featurize_full
from src.text_utils import strip_identity

ROOT = Path(__file__).resolve().parent.parent
_STATE = {}


def _load():
    if not _STATE:
        _STATE["bundle"] = joblib.load(ROOT / "models" / "final_model.joblib")
        _STATE["tfidf"] = joblib.load(ROOT / "models" / "tfidf.joblib")
    return _STATE


def model_available():
    return (ROOT / "models" / "final_model.joblib").exists()


def score_text_pair(resume, jd, version="v2", ref=None):
    st = _load()
    resume = resume if isinstance(resume, str) else ""
    jd = jd if isinstance(jd, str) else ""
    tf = st["tfidf"]
    sim = float(tf.transform([strip_identity(resume)]).multiply(tf.transform([jd])).sum())
    feats, comp, analysis = featurize_full(resume, jd, sim, version, ref)
    row = pd.DataFrame([feats])
    raw = float(st["bundle"]["model"].score(row)[0])                     # regression head: rubric points
    p1, p2 = st["bundle"]["ordinal"].probs(row)                          # confidence only, not the score
    score = rubric.apply_caps(raw, comp)
    label = rubric.label_from_score(score)
    return dict(score=score, raw_score=round(raw, 1), label=label, label_name=rubric.LABEL_NAMES[label],
                p_at_least_partial=float(p1[0]), p_suitable=float(p2[0]),
                features=feats, components=comp, analysis=analysis)
