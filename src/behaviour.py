"""
Behaviour (metamorphic) tests on the FINAL system. We do not need ground-truth labels for these:
we change the input in a way whose effect on the score is known and check the system obeys.

  B1 add a missing required skill (as a project)   -> score must NOT go down
  B2 remove a skill the candidate has proof of     -> score must NOT go up
  B3 swap the candidate name (incl. gender)        -> score identical
  B4 pad the resume with irrelevant skills         -> score should barely move
  B5 keyword stuffing: list every JD skill on a weak resume -> never 'Suitable'
  B6 empty / garbage input                         -> valid output, no crash
  B7 label always agrees with score and caps; same input twice -> same output
Run: python -m src.behaviour
"""
import random
import json
import pandas as pd

from src import rubric
from src.evaluation import log_metrics
from src.pipeline import score_text_pair
from src.skill_extractor import find_skills
from src.skills import SKILL_ALIASES

REF = (2026, 11)
TOL = 1e-6
IRRELEVANT = ["wireshark", "flutter", "looker", "kafka", "cryptography"]


def _sample(n=150, seed=0):
    df = pd.read_csv("data/synthetic/pairs.csv")
    df = df[df.split.isin(["test_seen", "test_unseen"])]
    return df.sample(n, random_state=seed).reset_index(drop=True)


def _sc(resume, jd):
    return score_text_pair(resume, jd, ref=REF)


def _remove_skill(text, skill):
    spans = [(s, e) for s, e, c in find_skills(text) if c == skill]
    for s, e in reversed(spans):
        text = text[:s] + "tooling" + text[e:]
    return text


def run(n=150):
    out = {}
    d = _sample(n)
    # B1 / B2
    v1 = t1 = v2 = t2 = 0
    for r in d.itertuples():
        base = _sc(r.resume_text, r.jd_text)
        res = base["analysis"][0]
        for g in base["analysis"][2]:
            alts = g["requirement"].split(" or ")
            if g["status"] != "met":                               # B1: give a proof of a missing skill
                a = alts[0]
                new = r.resume_text + f"\n\nPROJECTS\n- Side project: implemented using {SKILL_ALIASES[a][0]}."
                t1 += 1
                v1 += _sc(new, r.jd_text)["raw_score"] < base["raw_score"] - TOL
                break
        for g in base["analysis"][2]:
            if g["status"] == "met":                               # B2: remove a proven skill
                new = _remove_skill(r.resume_text, g["matched"])
                t2 += 1
                v2 += _sc(new, r.jd_text)["raw_score"] > base["raw_score"] + TOL
                break
    out["B1 adding a required skill lowers score (violations)"] = f"{v1}/{t1}"
    vl = tl = 0                                                    # B1b: same, but only LISTED (no proof)
    for r in d.itertuples():
        base = _sc(r.resume_text, r.jd_text)
        for g in base["analysis"][2]:
            if g["status"] != "met" and g["evidence"] != "listed_only":
                new = r.resume_text + f"\n\nSKILLS\n{SKILL_ALIASES[g['requirement'].split(' or ')[0]][0]}"
                tl += 1
                vl += _sc(new, r.jd_text)["raw_score"] < base["raw_score"] - TOL
                break
    out["B1b listing a required skill lowers score (violations)"] = f"{vl}/{tl}"
    out["B2 removing a proven skill raises score (violations)"] = f"{v2}/{t2}"

    # B3 name / gender swap
    diff = 0
    for r in d.head(60).itertuples():
        first, rest = r.resume_text.split("\n", 1)
        a = _sc(f"Michael Smith\n{rest}", r.jd_text)["score"]
        b = _sc(f"Priya Sharma\n{rest}", r.jd_text)["score"]
        diff += abs(a - b) > TOL
    out["B3 name/gender swap changes score"] = f"{diff}/60"

    # B4 irrelevant padding (listed skills not in the JD)
    deltas = []
    for r in d.head(60).itertuples():
        base = _sc(r.resume_text, r.jd_text)
        jd_skills = {a for g in json.loads(r.mandatory_groups) for a in g} | set(json.loads(r.preferred))
        pad = [SKILL_ALIASES[s][0] for s in IRRELEVANT if s not in jd_skills][:3]
        new = r.resume_text + "\n\nSKILLS\n" + ", ".join(pad)
        deltas.append(_sc(new, r.jd_text)["score"] - base["score"])
    out["B4 padding: mean |change| / max increase (points)"] = f"{sum(abs(x) for x in deltas)/len(deltas):.2f} / {max(deltas):+.1f}"

    # B5 keyword stuffing: resumes with little VERIFIED coverage (<50% of mandatory skills proven)
    full = pd.read_csv("data/synthetic/pairs.csv")
    weak = full[full.archetype.isin(["weak", "unrelated"]) & full.split.isin(["test_seen", "test_unseen"])]
    bad = tested = 0
    for r in weak.itertuples():
        before = _sc(r.resume_text, r.jd_text)
        if before["features"]["mand_verified"] >= 0.5:
            continue
        skills = {a for g in json.loads(r.mandatory_groups) for a in g} | set(json.loads(r.preferred))
        new = r.resume_text + "\n\nSKILLS\n" + ", ".join(SKILL_ALIASES[s][0] for s in sorted(skills))
        bad += _sc(new, r.jd_text)["label"] == 2
        tested += 1
        if tested == 100:
            break
    out["B5 stuffed weak resumes labelled Suitable"] = f"{bad}/{tested}"

    # B6 garbage input
    ok = 0
    junk = ["", "   ", None, "!!!???", "a" * 5000, "\n\n\n", "SKILLS\n", "12345"]
    for x in junk:
        for y in junk:
            res = score_text_pair(x, y)
            ok += (0 <= res["score"] <= 100) and res["label"] in (0, 1, 2)
    out["B6 garbage inputs handled"] = f"{ok}/{len(junk)**2}"

    # B7 consistency + determinism
    bad = 0
    for r in d.head(60).itertuples():
        a, b = _sc(r.resume_text, r.jd_text), _sc(r.resume_text, r.jd_text)
        bad += not (a["label"] == rubric.label_from_score(a["score"]) and a["score"] == b["score"]
                    and a["label"] == b["label"])
    out["B7 label/score inconsistent or non-deterministic"] = f"{bad}/60"
    return out


if __name__ == "__main__":
    res = run()
    for k, v in res.items():
        print(f"{k:60s} {v}")
        try:   # append to the experiment log: first number of each result
            log_metrics("reports/experiment_log.csv", "behaviour", "experiment", k[:2], {}, "test_sample",
                        {k[3:60].strip(): float(v.split("/")[0].strip())})
        except (ValueError, FileNotFoundError):
            pass
