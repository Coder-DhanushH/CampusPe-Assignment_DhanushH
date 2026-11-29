"""
Step 3: baselines, three model families (each as two ordinal classifiers), model selection.

RULES OF THE GAME
  * Models are FIT on 'train' only.
  * Hyper-parameters AND the final model are chosen on 'val' only (macro-F1, tie -> QWK).
  * test_seen / test_unseen are only REPORTED, never used to choose anything.
  * 'final system' = ML score + rule layer (caps). We also report the ML score WITHOUT caps
    so you can see how much the rules contribute.
Run: python -m src.train
"""
import itertools
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import rubric
from src.evaluation import (comp_rows, log_metrics, log_start, md_table, metrics, with_caps,
                            without_caps)
from src.features import FEATURE_NAMES
from src.ordinal import GRID, OrdinalModel

LOG = "reports/experiment_log.csv"
REPORT_SPLITS = ["val", "test_seen", "test_unseen"]


def load():
    X = pd.read_csv("data/processed/features.csv")
    pairs = pd.read_csv("data/synthetic/pairs.csv")
    meta = pairs[["pair_id", "latent_score", "mand_cov", "pref_cov", "exp_score", "edu_score",
                  "all_mentioned", "edu_ok"]]
    X = X.merge(meta, on="pair_id", how="left")
    return {s: X[X.split == s].reset_index(drop=True) for s in ["train", "val", "test_seen", "test_unseen"]}


# ------------------------------- baselines -------------------------------
def tfidf_baseline(D):
    """Score = TF-IDF cosine rescaled to 0-100; two thresholds tuned on TRAIN to maximise macro-F1."""
    p99 = np.percentile(D["train"].tfidf_sim, 99)
    base = lambda df: 100 * np.clip(df.tfidf_sim.values / p99, 0, 1)
    tr, ytr = base(D["train"]), D["train"].label.values
    best = (-1, 20, 50)
    for t1 in range(5, 90, 5):
        for t2 in range(t1 + 5, 100, 5):
            pred = np.where(tr < t1, 0, np.where(tr < t2, 1, 2))
            f = f1_score(ytr, pred, average="macro")
            if f > best[0]:
                best = (f, t1, t2)
    _, t1, t2 = best
    # piecewise-linear rescale so the tuned thresholds land on 40 and 70 (our label cut-offs)
    return (lambda df: np.interp(base(df), [0, t1, t2, 100], [0, 40, 70, 100])), dict(t1=t1, t2=t2)


def hand_formula(df, caps=True):
    raw = np.array([rubric.base_score(c) for c in comp_rows(df)])
    return with_caps(raw, df) if caps else without_caps(raw)


def ceiling(df):
    """Noise-free rubric on the TRUE structure (uses analysis columns): shows how much label
    noise limits ANY model. A reference, not a model."""
    comps = [dict(mand=r.mand_cov, pref=r.pref_cov, exp=r.exp_score, edu=r.edu_score,
                  all_mentioned=bool(r.all_mentioned), edu_ok=bool(r.edu_ok)) for r in df.itertuples()]
    return np.array([rubric.apply_caps(s, c) for s, c in zip(df.latent_score, comps)])


# --------------------------------- main ---------------------------------
def main():
    D = load()
    log_start(LOG)
    rows = []        # for the markdown results table

    def record(name, caps_label, score_fn, params=None, stage="final"):
        for sp in REPORT_SPLITS:
            m, cm = metrics(D[sp].label, score_fn(D[sp]), D[sp].score)
            log_metrics(LOG, name, stage, name, params or {}, sp, m)
            rows.append(dict(model=name, rules=caps_label, split=sp, **{k: round(v, 3) for k, v in m.items()}))

    # --- baselines
    tf_fn, tf_p = tfidf_baseline(D)
    record("baseline: TF-IDF threshold", "no", tf_fn, tf_p, "baseline")
    record("baseline: hand formula (rubric weights, no noise)", "yes", lambda d: hand_formula(d, True), stage="baseline")
    record("baseline: hand formula, no caps", "no", lambda d: hand_formula(d, False), stage="baseline")
    record("reference: noise-free rubric on TRUE structure", "yes", ceiling, stage="reference")

    # --- model grid, selected on VAL only (with the rule layer = the final system)
    best, fitted = {}, {}
    for fam, plist in GRID.items():
        for p in plist:
            mdl = OrdinalModel(fam, p, FEATURE_NAMES).fit(D["train"], D["train"].label)
            sc = with_caps(mdl.score(D["val"]), D["val"])
            m, _ = metrics(D["val"].label, sc, D["val"].score)
            log_metrics(LOG, f"{fam}", "grid", fam, p, "val", m)
            key = (m["macro_f1"], m["qwk"])
            if fam not in best or key > best[fam][0]:
                best[fam] = (key, p)
                fitted[fam] = mdl
            print(f"  grid {fam:7s} {json.dumps(p):38s} val macro-F1={m['macro_f1']:.3f} QWK={m['qwk']:.3f}")
    for fam, mdl in fitted.items():
        nm = {"logreg": "Logistic Regression", "rf": "Random Forest", "hgb": "HistGradientBoosting"}[fam]
        record(f"{nm} (ordinal)", "yes", lambda d, m=mdl: with_caps(m.score(d), d), mdl.params)
        record(f"{nm} (ordinal), ML only", "no", lambda d, m=mdl: without_caps(m.score(d)), mdl.params)

    # --- selection: best family on VAL (macro-F1, then QWK)
    winner = max(best, key=lambda f: best[f][0])
    final = fitted[winner]
    joblib.dump(dict(model=final, family=winner, params=final.params, features=FEATURE_NAMES,
                     val_macro_f1=best[winner][0][0]), "models/ordinal_model.joblib")

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for sp in REPORT_SPLITS:
        print(f"\n=== {sp} ===")
        print(df[df.split == sp].drop(columns="split").to_string(index=False))
    print(f"\nSELECTED on validation only: {winner} {final.params}")
    for sp in REPORT_SPLITS:
        _, cm = metrics(D[sp].label, with_caps(final.score(D[sp]), D[sp]))
        print(f"confusion matrix (rows=true, cols=pred; Unsuit/Partial/Suit) {sp}:\n{cm}")
    with open("reports/model_results.md", "w") as f:
        f.write(f"Selected on validation only: **{winner}** {json.dumps(final.params)}\n\n")
        for sp in REPORT_SPLITS:
            f.write(f"### {sp}\n\n" + md_table(df[df.split == sp].to_dict("records"),
                    ["model", "rules", "macro_f1", "qwk", "accuracy", "recall_unsuitable",
                     "recall_partial", "recall_suitable", "score_mae"]) + "\n")


if __name__ == "__main__":
    main()
