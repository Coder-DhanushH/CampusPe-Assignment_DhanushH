"""
Step 3 experiments (appends to reports/experiment_log.csv; run AFTER src.train):
  A. Random vs grouped split  -> how much does JD leakage inflate scores?  (critical question 1)
  B. Ablations                -> what does the model actually use? (incl. n_skills shortcut check)
  C. Bootstrap CIs            -> are differences between models bigger than noise?
Run: python -m src.experiments
"""
import time
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold

from src.evaluation import log_metrics, md_table, metrics, with_caps, without_caps
from src.features import FEATURE_NAMES
from src.ordinal import OrdinalModel
from src.train import LOG, hand_formula, load

REPORT = []


def say(s=""):
    print(s)
    REPORT.append(s)


def macro_f1_of(model, tr, te):
    sc = without_caps(model.fit(tr, tr.label).score(te))
    return metrics(te.label, sc)[0]["macro_f1"]


# ------------------------------ A. leakage ------------------------------
def leakage(D, fam, params):
    pairs = pd.read_csv("data/synthetic/pairs.csv")
    pool = pd.concat([D["train"], D["val"]]).reset_index(drop=True)          # style A/B, 204 JDs
    pool = pool.merge(pairs[["pair_id", "jd_id", "resume_text", "jd_text"]], on="pair_id")
    say("## A. Random split vs grouped (by JD) split, 5 folds, ML only (no caps)\n")
    say(f"Pool: {len(pool)} pairs from {pool.jd_id.nunique()} JDs (train+val). The test sets are NOT used here.\n")
    rows = []
    for split_name, splitter, groups in [("random KFold", KFold(5, shuffle=True, random_state=0), None),
                                         ("grouped by JD", GroupKFold(5), pool.jd_id)]:
        f_feat, f_text = [], []
        for tri, tei in splitter.split(pool, groups=groups):
            tr, te = pool.iloc[tri], pool.iloc[tei]
            f_feat.append(macro_f1_of(OrdinalModel(fam, params, FEATURE_NAMES), tr, te))
            # leakage-prone model: Random Forest on raw TF-IDF of resume + JD text (can memorise JDs)
            tf = TfidfVectorizer(max_features=500, stop_words="english", sublinear_tf=True)
            tf.fit(pd.concat([tr.resume_text, tr.jd_text]))
            mk = lambda d: sp.hstack([tf.transform(d.resume_text), tf.transform(d.jd_text)]).tocsr()
            rf = RandomForestClassifier(n_estimators=60, random_state=0, n_jobs=1).fit(mk(tr), tr.label)
            f_text.append(f1_score(te.label, rf.predict(mk(te)), average="macro"))
        for name, vals in [("13 engineered features + HGB (ordinal)", f_feat),
                           ("raw TF-IDF text + Random Forest", f_text)]:
            rows.append(dict(model=name, split=split_name, macro_f1=f"{np.mean(vals):.3f}", std=f"{np.std(vals):.3f}"))
            log_metrics(LOG, "leakage", "experiment", name, {"split": split_name}, "cv5",
                        {"macro_f1": np.mean(vals), "std": np.std(vals)})
    say(md_table(rows, ["model", "split", "macro_f1", "std"]))

    # --- how to check a suspicious score: leaked column, shuffled labels, noise ceiling
    from src.train import ceiling
    ceil = metrics(pool.label, ceiling(pool))[0]["macro_f1"]
    gkf = GroupKFold(5)
    leak, shuf = [], []
    rng = np.random.default_rng(0)
    for tri, tei in gkf.split(pool, groups=pool.jd_id):
        tr, te = pool.iloc[tri].copy(), pool.iloc[tei].copy()
        tr["leak_score"], te["leak_score"] = tr["score"], te["score"]          # label-derived column
        leak.append(macro_f1_of(OrdinalModel(fam, params, FEATURE_NAMES + ["leak_score"]), tr, te))
        tr2 = tr.copy()
        tr2["label"] = rng.permutation(tr2.label.values)                          # destroy the signal
        shuf.append(f1_score(te.label, [0 if v < 40 else 1 if v < 70 else 2 for v in without_caps(
            OrdinalModel(fam, params, FEATURE_NAMES).fit(tr2, tr2.label).score(te))], average="macro"))
    rows2 = [dict(check="noise ceiling (noise-free rubric, true structure)", macro_f1=f"{ceil:.3f}"),
             dict(check="honest model (grouped CV)", macro_f1=rows[2]["macro_f1"]),
             dict(check="model + accidentally leaked 'score' column", macro_f1=f"{np.mean(leak):.3f}"),
             dict(check="labels shuffled in training (must be ~chance)", macro_f1=f"{np.mean(shuf):.3f}")]
    for r in rows2:
        log_metrics(LOG, "leakage_checks", "experiment", r["check"], {}, "cv5", {"macro_f1": float(r["macro_f1"])})
    say("\nChecks for a suspiciously high score:\n")
    say(md_table(rows2, ["check", "macro_f1"]))
    say("Reading: a score clearly ABOVE the noise ceiling suggests leakage; a shuffled-label model "
        "far above chance (~0.33) means the pipeline leaks.\n")
    return rows


# ------------------------------ B. ablations ------------------------------
GROUPS = {
    "mandatory (4)": ["mand_verified", "mand_mentioned", "mand_signal", "no_mandatory_parsed"],
    "preferred (2)": ["pref_verified", "pref_mentioned"],
    "experience (3)": ["exp_ratio", "exp_unknown", "exp_gap_years"],
    "education (3)": ["edu_met", "edu_unknown", "edu_gap"],
    "tfidf_sim": ["tfidf_sim"],
}


def ablations(D, fam, params):
    say("\n## B. Ablations (ML only, no caps; fit on train)\n")
    rows = []

    def run(name, feats):
        m = OrdinalModel(fam, params, feats).fit(D["train"], D["train"].label)
        out = {"setup": name}
        for sp_ in ("val", "test_unseen"):
            r, _ = metrics(D[sp_].label, without_caps(m.score(D[sp_])))
            out[f"{sp_} macro-F1"], out[f"{sp_} QWK"] = round(r["macro_f1"], 3), round(r["qwk"], 3)
            log_metrics(LOG, "ablation", "experiment", name, {"family": fam}, sp_, r)
        rows.append(out)

    run("ALL 13 features (final)", FEATURE_NAMES)
    run("final + n_skills (dropped shortcut)", FEATURE_NAMES + ["d_n_skills"])
    run("final + evidence_ratio (dropped)", FEATURE_NAMES + ["d_evidence_ratio"])
    for g, fs in GROUPS.items():
        run(f"remove {g}", [f for f in FEATURE_NAMES if f not in fs])
    run("ONLY n_skills", ["d_n_skills"])
    run("ONLY tfidf_sim", ["tfidf_sim"])
    run("ONLY mandatory (4)", GROUPS["mandatory (4)"])
    say(md_table(rows, ["setup", "val macro-F1", "val QWK", "test_unseen macro-F1", "test_unseen QWK"]))


# ------------------------------ C. bootstrap ------------------------------
def bootstrap(D, final, n_boot=500):
    say("\n## C. Bootstrap 95% CIs (resampling whole JDs), Step-3 ordinal system (ML + caps) vs hand formula\n")
    pairs = pd.read_csv("data/synthetic/pairs.csv")[["pair_id", "jd_id"]]
    lr = joblib.load("models/ordinal_model.joblib")  # selected model
    from src.ordinal import OrdinalModel as OM
    lrm = OM("logreg", {"C": 10.0}, FEATURE_NAMES).fit(D["train"], D["train"].label)
    rng = np.random.default_rng(0)
    rows = []
    for sp_ in ("val", "test_seen", "test_unseen"):
        d = D[sp_].merge(pairs, on="pair_id")
        y = d.label.values
        preds = {"hand formula": hand_formula(d, True), f"{lr['family'].upper()} (selected)": with_caps(final.score(d), d),
                 "Logistic Regression": with_caps(lrm.score(d), d)}
        preds = {k: np.array([0 if s < 40 else 1 if s < 70 else 2 for s in v]) for k, v in preds.items()}
        idx = d.groupby("jd_id").indices
        jds = list(idx)
        boots = {k: [] for k in preds}
        for _ in range(n_boot):
            pick = np.concatenate([idx[j] for j in rng.choice(jds, len(jds))])
            for k, p in preds.items():
                boots[k].append(f1_score(y[pick], p[pick], average="macro"))
        names = list(preds)
        for k in names:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            rows.append(dict(split=sp_, model=k, macro_f1=f"{f1_score(y, preds[k], average='macro'):.3f}",
                             ci95=f"[{lo:.3f}, {hi:.3f}]"))
        diff = np.array(boots[names[1]]) - np.array(boots["hand formula"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(split=sp_, model=f"difference {names[1]} - hand formula", macro_f1=f"{diff.mean():+.3f}",
                         ci95=f"[{lo:+.3f}, {hi:+.3f}]"))
        log_metrics(LOG, "bootstrap", "experiment", names[1], {}, sp_, {"diff_vs_hand_mean": diff.mean(), "diff_lo": lo, "diff_hi": hi})
    say(md_table(rows, ["split", "model", "macro_f1", "ci95"]))


def main():
    D = load()
    saved = joblib.load("models/ordinal_model.joblib")
    fam, params, final = saved["family"], saved["params"], saved["model"]
    say(f"Selected model: {fam} {params}\n")
    t = time.time()
    leakage(D, fam, params)
    print(f"(leakage took {time.time()-t:.0f}s)")
    ablations(D, fam, params)
    bootstrap(D, final)
    open("reports/experiments.md", "w").write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
