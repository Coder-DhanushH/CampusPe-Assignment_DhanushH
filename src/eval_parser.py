"""
Score the parsers against the generator's ground truth, and log to the experiment log.
Run: python -m src.eval_parser --version v1 --data data/synthetic/pairs.csv
"""
import argparse, json, csv, os
import numpy as np
import pandas as pd

from src.resume_parser import parse_resume
from src.jd_parser import parse_jd

REF = (2026, 11)
EDU_MAP = {None: None, "bachelor": "bachelor", "master": "master"}
LOG = "reports/parser_log.csv"


def eval_resumes(df, version):
    rows = []
    for r in df.itertuples():
        res = parse_resume(r.resume_text, version, REF)
        true = json.loads(r.cand_skills)
        got = res["skills"]
        tp = len(set(true) & set(got))
        ev_ok = [got[s] == true[s] for s in set(true) & set(got)]
        exp_hidden = not r.exp_known
        ty = r.true_years
        rows.append(dict(
            sty=r.resume_style, skill_p=tp / max(1, len(got)), skill_r=tp / max(1, len(true)),
            evidence_acc=np.mean(ev_ok) if ev_ok else np.nan,
            exp_hidden_detected=(not res["exp_known"]) if exp_hidden else np.nan,
            years_ok=(res["years"] is not None and abs(res["years"] - ty) <= 0.1)
                     if (not exp_hidden and ty and ty > 0) else np.nan,
            edu_ok=(res["edu_level"] == r.cand_edu) if r.edu_known else np.nan,
            edu_hidden_detected=(res["edu_level"] is None) if not r.edu_known else np.nan))
    return pd.DataFrame(rows)


def eval_jds(df, version):
    rows = []
    for r in df.drop_duplicates("jd_id").itertuples():
        p = parse_jd(r.jd_text, version)
        tm = {frozenset(g) for g in json.loads(r.mandatory_groups)}
        pm = set(json.loads(r.preferred))
        rows.append(dict(
            sty=r.jd_style,
            mand_ok=({frozenset(g) for g in p["mandatory"]} == tm),
            pref_ok=(set(p["preferred"]) == pm),
            years_ok=(p["min_years"] == r.min_years),
            edu_ok=(p["edu_req"] == (None if pd.isna(r.edu_req) else r.edu_req))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2")
    ap.add_argument("--data", default="data/synthetic/pairs.csv")
    ap.add_argument("--splits", default="val,test_seen,test_unseen")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    df = df[df.split.isin(a.splits.split(","))]
    rs, js = eval_resumes(df, a.version), eval_jds(df, a.version)
    out = []
    for style in sorted(rs.sty.unique()):
        r, j = rs[rs.sty == style], js[js.sty == style]
        m = {"resume_skill_recall": r.skill_r.mean(), "resume_skill_precision": r.skill_p.mean(),
             "evidence_accuracy": r.evidence_acc.mean(), "years_accuracy": r.years_ok.mean(),
             "hidden_exp_detected": r.exp_hidden_detected.mean(), "edu_accuracy": r.edu_ok.mean(),
             "hidden_edu_detected": r.edu_hidden_detected.mean(),
             "jd_mandatory_exact": j.mand_ok.mean(), "jd_preferred_exact": j.pref_ok.mean(),
             "jd_years_accuracy": j.years_ok.mean(), "jd_edu_accuracy": j.edu_ok.mean()}
        out.append((style, m))
    table = pd.DataFrame({f"style_{s}": m for s, m in out}).round(3)
    print(f"\nParser {a.version} on {os.path.basename(a.data)} splits={a.splits}\n{table}\n")
    os.makedirs("reports", exist_ok=True)
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["experiment", "parser_version", "dataset", "splits", "style", "metric", "value"])
        for s, m in out:
            for k, v in m.items():
                w.writerow(["parser_eval" + a.tag, a.version, os.path.basename(a.data),
                            a.splits, s, k, round(float(v), 4)])


if __name__ == "__main__":
    main()
