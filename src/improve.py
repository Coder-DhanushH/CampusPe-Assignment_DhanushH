"""
Step 4 improvements, each a MEASURABLE hypothesis from the error analysis:
  H1 (score mapping): 40/70 on 50*(p1+p2) means 'p1 >= 0.8' for Partial -> Partial candidates are
      pushed to Unsuitable. Fix: monotone piece-wise-linear re-mapping of the raw score whose two knots
      (t1, t2) are tuned on TRAIN out-of-fold predictions (never on val/test), so 40 and 70 land where
      macro-F1 is best.
  H2 (score meaning): 50*(p1+p2) saturates at 0/100 (MAE ~17 points). Fix: a regression head trained
      directly on the rubric score (HGB regressor, same monotone constraints).
Selection on VAL only; reporting on test_seen, test_unseen and an independent seed-43 dataset.
Run: python -m src.improve
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import rubric
from src.evaluation import cap_array, capped, log_metrics, md_table, metrics
from src.features import FEATURE_NAMES, featurize_full
from src.ordinal import OrdinalModel
from src.scorer import RegressionScorer, SCORER_FEATURES
from src.text_utils import strip_identity
from src.train import LOG, hand_formula, load

REF = (2026, 11)


# ----------------------------- data helpers -----------------------------
def with_jd(df):
    pairs = pd.read_csv("data/synthetic/pairs.csv")[["pair_id", "jd_id"]]
    return df.merge(pairs, on="pair_id")


def fresh_frame():
    """Independent seed-43 dataset, featurised with the SAVED tf-idf (fitted on seed-42 train only)."""
    p = pd.read_csv("data/synthetic/pairs_fresh.csv")
    tf = joblib.load("models/tfidf.joblib")
    sims = tf.transform(p.resume_text.map(strip_identity)).multiply(tf.transform(p.jd_text)).sum(axis=1).A1
    rows = []
    for r, s in zip(p.itertuples(), sims):
        f, c, _ = featurize_full(r.resume_text, r.jd_text, s, "v2", REF)
        rows.append({**f, **{"c_" + k: c[k] for k in ["mand", "pref", "exp", "edu", "all_mentioned", "edu_ok"]}})
    X = pd.DataFrame(rows)
    X["pair_id"], X["category"], X["label"], X["score"] = p.pair_id, p.category, p.label, p.score
    X["split"] = "fresh"
    return X


# ----------------------------- H1: threshold calibration -----------------------------
def remap(raw, t1, t2):
    return np.interp(raw, [0, t1, t2, 100], [0, 40, 70, 100])


def tune_knots(raw, y, caps):
    from sklearn.metrics import f1_score
    best = (-1, 40, 70)
    for t1 in np.arange(10, 60.1, 1.0):
        for t2 in np.arange(t1 + 5, 100, 1.0):
            s = capped(remap(raw, t1, t2), caps)
            pred = np.where(s < 40, 0, np.where(s < 70, 1, 2))
            f = f1_score(y, pred, average="macro")
            if f > best[0]:
                best = (f, t1, t2)
    return best


def oof_raw(train, fam, params, n=5):
    tr = with_jd(train)
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(n).split(tr, groups=tr.jd_id):
        m = OrdinalModel(fam, params, FEATURE_NAMES).fit(tr.iloc[a], tr.label.iloc[a])
        oof[b] = m.score(tr.iloc[b])
    return oof


# ----------------------------- H2: regression head -----------------------------
def lab_(sc):
    return np.where(sc < 40, 0, np.where(sc < 70, 1, 2))


def main():
    D = load()
    base_bundle = joblib.load("models/ordinal_model.joblib")
    fam, params, base = base_bundle["family"], base_bundle["params"], base_bundle["model"]
    F = fresh_frame()
    sets = {"val": D["val"], "test_seen": D["test_seen"], "test_unseen": D["test_unseen"], "fresh(seed43)": F}
    caps = {k: cap_array(v) for k, v in sets.items()}

    # ---- H1: knots from TRAIN out-of-fold scores
    tr = D["train"]
    oof = oof_raw(tr, fam, params)
    f, t1, t2 = tune_knots(oof, tr.label.values, cap_array(tr))
    print(f"H1 knots tuned on train OOF: t1={t1:.0f}, t2={t2:.0f} (OOF macro-F1 {f:.3f}; defaults would be 40/70)")

    # ---- H2/H3/H4: regression head. Family (linear / trees), hyper-parameters and the feature set
    # (with / without tfidf_sim) are all chosen on VAL macro-F1 (tie -> lower MAE)
    cands = []
    featsets = [("with tfidf_sim", FEATURE_NAMES), ("no tfidf_sim", SCORER_FEATURES)]
    for fname, feats in featsets:
        trials = [("linear", 0, 0.0)] + [("hgb", d, lr) for d, lr in [(2, 0.1), (3, 0.1), (3, 0.05), (4, 0.05)]]
        for fam_, depth, lr in trials:
            r = RegressionScorer(fam_, depth, lr, feats).fit(tr, tr.score)
            m, _ = metrics(D["val"].label, capped(r.score(D["val"]), caps["val"]), D["val"].score)
            print(f"  reg {fam_:6s} {fname:15s} depth={depth} lr={lr}: val macro-F1 {m['macro_f1']:.3f}  MAE {m['score_mae']:.2f}")
            cands.append((m["macro_f1"], -m["score_mae"], fam_, fname, r))
    # selection rule: val macro-F1 (3 decimals); ties -> FEWER features (simpler); then lower score error
    best = max(cands, key=lambda c: (round(c[0], 3), -len(c[4].features), c[1]))
    reg = best[4]
    print(f"selected on val: {best[2]} / {best[3]} {reg.params}")
    pool = pd.concat([D["val"], D["test_seen"], D["test_unseen"]])
    pool_caps = cap_array(pool)
    print("\nComparison of the best candidate of each (family, feature set), pooled val+test:")
    for fam_ in ["hgb", "linear"]:
        for fname, _ in featsets:
            r = max([c for c in cands if c[2] == fam_ and c[3] == fname], key=lambda c: (round(c[0], 3), c[1]))[4]
            sc = capped(r.score(pool), pool_caps)
            dev = sc - hand_formula(pool, True)
            err = lab_(sc) != pool.label.values
            u = pool.exp_unknown.values == 1
            row = {k: metrics(d.label, capped(r.score(d), caps[k]))[0]["macro_f1"] for k, d in sets.items()}
            print(f"  {fam_:6s} {fname:15s} F1 " + " ".join(f"{k}={v:.3f}" for k, v in row.items()) +
                  f" | unknown-exp rows: bias {dev[u].mean():+.2f} err {err[u].mean():.1%} | known: bias {dev[~u].mean():+.2f} | total errors {err.sum()}")
            log_metrics(LOG, "step4", "H3H4", f"{fam_} {fname}", r.params, "pooled",
                        dict(bias_unknown_exp=dev[u].mean(), err_unknown_exp=err[u].mean(), bias_known=dev[~u].mean(), total_errors=err.sum()))
    if reg.family == "linear":
        print("\nLearned weights of the selected linear scorer (score points) vs the rubric:")
        for k, v in reg.coefficients().items():
            print(f"    {k:18s} {v:+7.2f}")

    systems = {
        "S0 Step-3 system: 50*(p1+p2), thresholds 40/70": lambda d, k: capped(base.score(d), caps[k]),
        "H1 re-mapped score (knots tuned on train OOF)": lambda d, k: capped(remap(base.score(d), t1, t2), caps[k]),
        "H2 regression head (selected on val)": lambda d, k: capped(reg.score(d), caps[k]),
        "reference: hand formula (rubric on parsed data)": lambda d, k: hand_formula(d, True),
    }
    rows = []
    for name, fn in systems.items():
        for k, d in sets.items():
            m, cm = metrics(d.label, fn(d, k), d.score)
            log_metrics(LOG, "step4", "improvement", name, {"t1": t1, "t2": t2} if name.startswith("H1") else {}, k, m)
            rows.append(dict(system=name, split=k, macro_f1=f"{m['macro_f1']:.3f}", qwk=f"{m['qwk']:.3f}",
                             rec_U=f"{m['recall_unsuitable']:.3f}", rec_P=f"{m['recall_partial']:.3f}",
                             rec_S=f"{m['recall_suitable']:.3f}", score_MAE=f"{m['score_mae']:.1f}"))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))
    # ---- paired bootstrap over JDs: is H2 different from S0 / from the hand formula?
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    print("\nPaired bootstrap (resampling JDs) of macro-F1 differences, 95% CI:")
    for k in ["val", "test_seen", "test_unseen"]:
        d = with_jd(sets[k]); y = d.label.values
        lab = lambda sc: np.where(sc < 40, 0, np.where(sc < 70, 1, 2))
        p_s0, p_h2, p_hf = (lab(capped(base.score(d), caps[k])), lab(capped(reg.score(d), caps[k])), lab(hand_formula(d, True)))
        idx = d.groupby("jd_id").indices; jds = list(idx)
        diffs = {"H2 - S0": [], "H2 - hand formula": []}
        for _ in range(500):
            pick = np.concatenate([idx[j] for j in rng.choice(jds, len(jds))])
            f = lambda p: f1_score(y[pick], p[pick], average="macro")
            f2 = f(p_h2); diffs["H2 - S0"].append(f2 - f(p_s0)); diffs["H2 - hand formula"].append(f2 - f(p_hf))
        for n, v in diffs.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            print(f"  {k:12s} {n:20s} {np.mean(v):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            log_metrics(LOG, "step4", "bootstrap", n, {}, k, {"mean": np.mean(v), "lo": lo, "hi": hi})

    # ---- FINAL bundle: regression head sets the score; ordinal classifiers give confidence only
    final_reg = reg                                                    # already fitted on train only
    joblib.dump(dict(model=final_reg, ordinal=base, family="hgb-regression", params=reg.params,
                     features=FEATURE_NAMES, val_macro_f1=float(best[0]), weights=(reg.coefficients() if reg.family == "linear" else None)), "models/final_model.joblib")
    print("\nsaved models/final_model.joblib (regression head", reg.params, ")")


if __name__ == "__main__":
    main()
