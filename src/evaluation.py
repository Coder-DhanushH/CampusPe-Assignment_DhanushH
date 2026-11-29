"""Metrics beyond accuracy + the rule layer (caps) applied to model scores."""
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             recall_score)
from src import rubric

LABELS = [0, 1, 2]


def comp_rows(df):
    """Rubric components of the PARSED pair (columns c_*), one dict per row."""
    return [dict(mand=r.c_mand, pref=r.c_pref, exp=r.c_exp, edu=r.c_edu,
                 all_mentioned=bool(r.c_all_mentioned), edu_ok=bool(r.c_edu_ok))
            for r in df.itertuples()]


def with_caps(raw_scores, df):
    return np.array([rubric.apply_caps(s, c) for s, c in zip(raw_scores, comp_rows(df))])


def without_caps(raw_scores):
    return np.array([round(float(min(100.0, max(0.0, s))), 1) for s in raw_scores])


def metrics(y_true, scores, true_scores=None):
    y_true = np.asarray(y_true)
    y_pred = np.array([rubric.label_from_score(s) for s in scores])
    rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    out = dict(macro_f1=f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
               accuracy=accuracy_score(y_true, y_pred),
               qwk=cohen_kappa_score(y_true, y_pred, weights="quadratic"),
               recall_unsuitable=rec[0], recall_partial=rec[1], recall_suitable=rec[2])
    if true_scores is not None:
        out["score_mae"] = float(np.mean(np.abs(np.asarray(scores) - np.asarray(true_scores))))
    return out, confusion_matrix(y_true, y_pred, labels=LABELS)


# ---------------- experiment log (one CSV for every number we report) ----------------
import csv
import json
import os

LOG_FIELDS = ["exp_id", "stage", "model", "params", "split", "metric", "value"]


def log_start(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(LOG_FIELDS)


def log_metrics(path, exp_id, stage, model, params, split, mdict):
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        for k, v in mdict.items():
            w.writerow([exp_id, stage, model, json.dumps(params, sort_keys=True), split, k, round(float(v), 4)])


def md_table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows) + "\n"


# ---------------- vectorised caps (same rule as rubric.apply_caps, for fast tuning) ----------------
def cap_array(df):
    """Per-row cap value from the rubric rules (inf = no cap). Mirrors rubric.cap_value exactly."""
    caps = []
    for c in comp_rows(df):
        v = rubric.cap_value(c)
        caps.append(np.inf if v is None else v)
    return np.array(caps)


def capped(scores, caps):
    return np.round(np.clip(np.minimum(np.asarray(scores, float), caps), 0, 100), 1)
