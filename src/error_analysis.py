"""
Step 4: error analysis of the FINAL system (regression head + caps + 40/70 thresholds).
  1. WHY is each error wrong?  label noise | parse ambiguity | model error   (a decomposition)
  2. WHERE does it fail?       by profile (archetype), job category, text style, missing information
  3. Over/under-fitting        train vs val vs test, depth sweep, learning curve
  4. Case studies              the clearest failures, with the evidence
Writes reports/error_analysis.md and reports/error_cases.md.   Run: python -m src.error_analysis
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import rubric
from src.evaluation import cap_array, capped, comp_rows, md_table, metrics
from src.improve import with_jd
from src.scorer import RegressionScorer
from src.train import ceiling, hand_formula, load

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def lab(s):
    return np.array([rubric.label_from_score(x) for x in s])


def build_frame(D):
    pairs = pd.read_csv("data/synthetic/pairs.csv")[[
        "pair_id", "jd_id", "archetype", "exp_known", "edu_known", "true_years", "resume_style",
        "min_years", "edu_req", "mandatory_groups", "preferred", "cand_skills", "cand_edu",
        "resume_text", "jd_text"]]
    final = joblib.load("models/final_model.joblib")
    base = joblib.load("models/ordinal_model.joblib")["model"]
    parts = []
    for sp in ["val", "test_seen", "test_unseen"]:
        d = D[sp].merge(pairs, on="pair_id")
        caps = cap_array(d)
        d["final_score"] = capped(final["model"].score(d), caps)
        d["s0_score"] = capped(base.score(d), caps)
        d["hand_score"] = hand_formula(d, True)
        d["ceil_score"] = ceiling(d)
        for k in ["final", "s0", "hand", "ceil"]:
            d[f"{k}_label"] = lab(d[f"{k}_score"])
        d["split2"] = sp
        parts.append(d)
    A = pd.concat(parts, ignore_index=True)
    return A, final, base


def cause_of(r, pred):
    if r.label == r[pred]:
        return "correct"
    if r.ceil_label != r.label:
        return "label noise"           # even the noise-free rubric on the TRUE structure disagrees
    if r.hand_label != r.label:
        return "parse ambiguity"       # rubric on PARSED data disagrees with rubric on true data
    return "model error"               # the formula is right, the model is wrong


def main():
    D = load()
    A, final, base = build_frame(D)
    for k in ["final", "s0"]:
        A[f"{k}_err"] = A[f"{k}_label"] != A.label
        A[f"{k}_cause"] = A.apply(lambda r, k=k: cause_of(r, f"{k}_label"), axis=1)
    n = len(A)

    say("# Error analysis of the final system\n")
    say(f"Pooled over validation + test_seen + test_unseen: {n} pairs. Final system = regression head + caps + 40/70 thresholds.\n")

    # ------------- 1. causes
    say("## 1. Why are the errors wrong?\n")
    rows = []
    for nm, k in [("Step-3 system (50*(p1+p2))", "s0"), ("Final system (regression head)", "final")]:
        e = A[A[f"{k}_err"]]
        c = e[f"{k}_cause"].value_counts()
        rows.append(dict(system=nm, errors=len(e), error_rate=f"{len(e)/n:.1%}",
                         label_noise=int(c.get("label noise", 0)), parse_ambiguity=int(c.get("parse ambiguity", 0)),
                         model_error=int(c.get("model error", 0))))
    say(md_table(rows, ["system", "errors", "error_rate", "label_noise", "parse_ambiguity", "model_error"]))
    say("`label noise` = even the noise-free rubric on the true structure gets the label wrong (irreducible for any model); "
        "`parse ambiguity` = the rubric applied to parsed data disagrees with the true structure; "
        "`model error` = the formula is right and the model is wrong (the only part a better model can fix).\n")
    e = A[A.final_err]
    say("Direction of the final system's errors (rows true, columns predicted):\n")
    ct = pd.crosstab(e.label.map(lambda x: rubric.LABEL_NAMES[x]), e.final_label.map(lambda x: rubric.LABEL_NAMES[x]))
    say("```\n" + ct.to_string() + "\n```\n")
    near = (e[["score"]].assign(d=lambda x: np.minimum((x.score - 40).abs(), (x.score - 70).abs()))).d
    say(f"{(near <= 5).mean():.0%} of the final system's errors have a true score within 5 points of a label threshold "
        f"(noise sd is 5), so most errors are borderline cases.\n")

    # ------------- 2. where
    say("## 2. Where does it fail?\n")
    for title, col in [("Profile (candidate archetype)", "archetype"), ("Job category (mobile and cybersecurity were never seen)", "category"),
                       ("Resume text style (A/B seen in training, C new)", "resume_style")]:
        g = A.groupby(col).agg(pairs=("final_err", "size"), errors=("final_err", "sum"), error_rate=("final_err", "mean"),
                               s0_error_rate=("s0_err", "mean"))
        g["noise_errors"] = A[A.final_err & (A.final_cause == "label noise")].groupby(col).size().reindex(g.index).fillna(0).astype(int)
        g["model_errors"] = A[A.final_err & (A.final_cause == "model error")].groupby(col).size().reindex(g.index).fillna(0).astype(int)
        g = g.reset_index()
        g["error_rate"] = g.error_rate.map("{:.1%}".format)
        g["s0_error_rate"] = g.s0_error_rate.map("{:.1%}".format)
        say(f"**{title}**\n")
        say(md_table(g.to_dict("records"), [col, "pairs", "errors", "error_rate", "s0_error_rate", "noise_errors", "model_errors"]))
    A["missing_info"] = np.where(~A.exp_known & ~A.edu_known, "experience + education hidden",
                         np.where(~A.exp_known, "experience hidden", np.where(~A.edu_known, "education hidden", "complete")))
    g = A.groupby("missing_info").agg(pairs=("final_err", "size"), errors=("final_err", "sum"), error_rate=("final_err", "mean")).reset_index()
    g["error_rate"] = g.error_rate.map("{:.1%}".format)
    say("**Missing information**\n")
    say(md_table(g.to_dict("records"), ["missing_info", "pairs", "errors", "error_rate"]))
    rec = []
    for k, nm in [(0, "Unsuitable"), (1, "Partially Suitable"), (2, "Suitable")]:
        s = A[A.label == k]
        rec.append(dict(true_label=nm, pairs=len(s), recall=f"{(s.final_label == k).mean():.3f}", s0_recall=f"{(s.s0_label == k).mean():.3f}"))
    say("**Recall per true class** (final vs the Step-3 system)\n")
    say(md_table(rec, ["true_label", "pairs", "recall", "s0_recall"]))

    # ------------- 3. over / under fitting
    say("## 3. Overfitting and underfitting\n")
    tr = with_jd(D["train"])
    rows = []
    for sp, d in [("train", D["train"]), ("val", D["val"]), ("test_seen", D["test_seen"]), ("test_unseen", D["test_unseen"])]:
        m, _ = metrics(d.label, capped(final["model"].score(d), cap_array(d)), d.score)
        rows.append(dict(split=sp, macro_f1=f"{m['macro_f1']:.3f}", qwk=f"{m['qwk']:.3f}", score_mae=f"{m['score_mae']:.2f}"))
    say("Final model, same metrics on seen and unseen data:\n")
    say(md_table(rows, ["split", "macro_f1", "qwk", "score_mae"]))
    rows = []
    for depth in [1, 2, 3, 4, 6]:
        r = RegressionScorer("hgb", depth, 0.1).fit(D["train"], D["train"].score)
        mt, _ = metrics(D["train"].label, capped(r.score(D["train"]), cap_array(D["train"])), D["train"].score)
        mv, _ = metrics(D["val"].label, capped(r.score(D["val"]), cap_array(D["val"])), D["val"].score)
        rows.append(dict(max_depth=depth, train_f1=f"{mt['macro_f1']:.3f}", val_f1=f"{mv['macro_f1']:.3f}",
                         gap=f"{mt['macro_f1'] - mv['macro_f1']:+.3f}", train_mae=f"{mt['score_mae']:.2f}", val_mae=f"{mv['score_mae']:.2f}"))
    say("Model capacity sweep with tree models (depth 1 = very simple, 6 = very flexible); the selected linear model is simpler than depth 1:\n")
    say(md_table(rows, ["max_depth", "train_f1", "val_f1", "gap", "train_mae", "val_mae"]))
    rows = []
    jds = tr.jd_id.unique()
    for frac in [0.1, 0.25, 0.5, 1.0]:
        tf_, vf_, tm_, vm_ = [], [], [], []
        for seed in range(3 if frac < 1 else 1):
            pick = np.random.default_rng(seed).choice(jds, max(2, int(len(jds) * frac)), replace=False)
            sub = tr[tr.jd_id.isin(pick)]
            r = final["model"].clone().fit(sub, sub.score)
            a, _ = metrics(sub.label, capped(r.score(sub), cap_array(sub)), sub.score)
            b, _ = metrics(D["val"].label, capped(r.score(D["val"]), cap_array(D["val"])), D["val"].score)
            tf_.append(a["macro_f1"]); vf_.append(b["macro_f1"]); tm_.append(a["score_mae"]); vm_.append(b["score_mae"])
        rows.append(dict(train_JDs=int(len(jds) * frac), train_f1=f"{np.mean(tf_):.3f}", val_f1=f"{np.mean(vf_):.3f}",
                         train_mae=f"{np.mean(tm_):.2f}", val_mae=f"{np.mean(vm_):.2f}"))
    say("Learning curve (training on a fraction of the training JDs, mean of 3 draws):\n")
    say(md_table(rows, ["train_JDs", "train_f1", "val_f1", "train_mae", "val_mae"]))

    open("reports/error_analysis.md", "w").write("\n".join(OUT) + "\n")

    # ------------- 4. case studies
    cases = []
    e = A[A.final_err].copy()
    e["gap"] = (e.final_score - e.score).abs()
    pick = []
    for cause, how, n_ in [("model error", "gap", 3), ("label noise", "near", 2), ("parse ambiguity", "gap", 1)]:
        s = e[e.final_cause == cause]
        if how == "near":
            s = s.assign(d=np.minimum((s.score - 40).abs(), (s.score - 70).abs())).sort_values("d")
        else:
            s = s.sort_values("gap", ascending=False)
        pick += list(s.head(n_).pair_id)
    st = e[(e.archetype == "stuffer") & ~e.pair_id.isin(pick)].sort_values("gap", ascending=False).head(1)
    pick += list(st.pair_id)
    for pid in pick:
        r = A[A.pair_id == pid].iloc[0]
        cs = json.loads(r.cand_skills)
        req = [" or ".join(g) for g in json.loads(r.mandatory_groups)]
        jd_req = [l.strip() for l in r.jd_text.split("\n") if any(w in l.lower() for w in ["experience", "year", "degree", "education", "qualif", "undergrad", "postgrad", "bachelor", "master"])]
        cases.append(f"### {pid}  ({r.category}, archetype {r.archetype}, style {r.resume_style}, {r.split2})\n\n"
                     f"- **True:** {rubric.LABEL_NAMES[r.label]} (score {r.score}). **Final system:** {rubric.LABEL_NAMES[r.final_label]} ({r.final_score}). "
                     f"Step-3 system: {rubric.LABEL_NAMES[r.s0_label]} ({r.s0_score}). Hand formula on parsed data: {r.hand_score}. Noise-free rubric on true structure: {r.ceil_score}.\n"
                     f"- **Cause: {r.final_cause}.**\n"
                     f"- JD mandatory: {', '.join(req)}; min years {r.min_years}; degree {r.edu_req}. JD experience/education lines: {jd_req}\n"
                     f"- True candidate skills (evidence): {cs}; true years {r.true_years}; experience hidden: {not r.exp_known}; education hidden: {not r.edu_known}\n"
                     f"- Model features: mand_verified {r.mand_verified:.2f}, mand_mentioned {r.mand_mentioned:.2f}, mand_signal {r.mand_signal:.2f}, "
                     f"pref_verified {r.pref_verified:.2f}, exp_ratio {r.exp_ratio:.2f}, exp_unknown {r.exp_unknown:.0f}, edu_met {r.edu_met:.0f}\n"
                     f"- Rubric components (parsed): mandatory {r.c_mand:.2f}, preferred {r.c_pref:.2f}, experience {r.c_exp:.2f}, education {r.c_edu:.2f}\n")
    open("reports/error_cases.md", "w").write("# Case studies (largest or clearest errors of the final system)\n\n" + "\n".join(cases))
    print("\nwrote reports/error_analysis.md and reports/error_cases.md")



if __name__ == "__main__":
    main()
