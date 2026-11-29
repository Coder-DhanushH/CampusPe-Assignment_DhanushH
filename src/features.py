"""
Requirement check (met / not_met / unknown) + pair features for the ML model.

STATUS RULES
  SKILLS      met      = skill used in work or a project
              unknown  = skill only LISTED (claim, no proof)  OR  skill not found in the resume.
              A skill is NEVER 'not_met': not mentioning a skill is not evidence that the
              candidate lacks it.
  EXPERIENCE  met | not_met (dated years found, below the minimum) | unknown (years not found)
  EDUCATION   met | not_met (degree found, below the requirement) | unknown (no degree found)
  'not_met' therefore always means CONFIRMED gap; 'unknown' means cannot confirm.
"""
from src.skills import related_to
from src import rubric
from src.resume_parser import parse_resume
from src.jd_parser import parse_jd

EDU_REQ_IDX = rubric.EDU_REQ_IDX
EDU_NAME = {1: "diploma", 2: "bachelor", 3: "master", 4: "phd"}
RANK = {"listed": 1, "project": 2, "work": 3}


def check_group(group, res):
    """Status of one requirement ('A or B' = one group). Returns dict."""
    skills = res["skills"]
    best_alt, best_ev = None, None
    for a in group:
        ev = skills.get(a)
        if ev and (best_ev is None or RANK[ev] > RANK[best_ev]):
            best_alt, best_ev = a, ev
    label = " or ".join(group)
    if best_ev in ("work", "project"):
        return dict(requirement=label, status="met", evidence=best_ev, matched=best_alt,
                    note=f"{best_alt} used in {'work experience' if best_ev == 'work' else 'a project'}")
    if best_ev == "listed":
        return dict(requirement=label, status="unknown", evidence="listed_only", matched=best_alt,
                    note=f"{best_alt} is listed but not backed by any work or project")
    related = [(r, skills[r]) for a in group for r in sorted(related_to(a)) if r in skills]
    note = "not found in the resume (unconfirmed, not a confirmed mismatch)"
    if related:
        note += f"; related skill present: {related[0][0]}"
    strong = any(e in ("work", "project") for _, e in related)
    return dict(requirement=label, status="unknown",
                evidence=("related" if strong else "related_weak") if related else "none",
                matched=None, note=note)


def assess_experience(res, jd):
    req, yrs = jd["min_years"], res["years"]
    if not req:
        return dict(status="not_specified", required_years=req, candidate_years=yrs,
                    note="no minimum experience required or stated")
    if yrs is None:
        return dict(status="unknown", required_years=req, candidate_years=None,
                    note="candidate experience could not be determined from the resume")
    ok = yrs >= req
    return dict(status="met" if ok else "not_met", required_years=req, candidate_years=yrs,
                note=f"{yrs:g} years found vs {req} required ({res['exp_source']})")


def assess_education(res, jd):
    req = EDU_REQ_IDX[jd["edu_req"]]
    if req == 0:
        return dict(status="not_specified", required=None, candidate=EDU_NAME.get(res["edu_level"]),
                    note="no degree requirement stated")
    if res["edu_level"] is None:
        return dict(status="unknown", required=jd["edu_req"], candidate=None,
                    note="no degree found in the resume")
    ok = res["edu_level"] >= req
    return dict(status="met" if ok else "not_met", required=jd["edu_req"],
                candidate=EDU_NAME[res["edu_level"]],
                note=f"{EDU_NAME[res['edu_level']]} vs {jd['edu_req']} required")


def analyse_pair(resume_text, jd_text, version="v2", ref=None):
    res = parse_resume(resume_text, version, ref)
    jd = parse_jd(jd_text, version)
    mand = [check_group(g, res) for g in jd["mandatory"]]
    pref = [check_group([p], res) for p in jd["preferred"]]
    return res, jd, mand, pref, assess_experience(res, jd), assess_education(res, jd)


# CUMULATIVE features ('at least this much evidence'), so that every skill-improving change can only
# RAISE each of them. With all of them constrained increasing, the score is monotone BY CONSTRUCTION:
#   absent -> related -> listed -> proven      (signal >= mentioned >= verified)
FEATURE_NAMES = [
    "mand_verified", "mand_mentioned", "mand_signal", "no_mandatory_parsed",
    "pref_verified", "pref_mentioned",
    "exp_ratio", "exp_unknown", "exp_gap_years",
    "edu_met", "edu_unknown", "edu_gap", "tfidf_sim",
]


def _frac(items, pred, empty):
    """Share of items satisfying pred. If there are NO items the category has no
    requirements, so 'met' shares are 1.0 (rule R1) and every other share is 0."""
    if not items:
        return empty
    return sum(1 for i in items if pred(i)) / len(items)


def featurize_full(resume_text, jd_text, tfidf_sim=0.0, version="v2", ref=None):
    """-> (features dict, rubric components dict, analysis tuple)."""
    analysis = analyse_pair(resume_text, jd_text, version, ref)
    res, jd, mand, pref, _exp, _edu = analysis
    f = {}
    is_verified = lambda i: i["status"] == "met"
    is_mentioned = lambda i: i["status"] == "met" or i["evidence"] == "listed_only"
    is_signal = lambda i: is_mentioned(i) or i["evidence"] in ("related", "related_weak")
    f["mand_verified"] = _frac(mand, is_verified, 1.0)       # no requirements -> 1.0 (rule R1)
    f["mand_mentioned"] = _frac(mand, is_mentioned, 1.0)
    f["mand_signal"] = _frac(mand, is_signal, 1.0)
    f["pref_verified"] = _frac(pref, is_verified, 1.0)
    f["pref_mentioned"] = _frac(pref, is_mentioned, 1.0)
    skills = res["skills"]
    req, yrs = jd["min_years"] or 0, res["years"]
    f["exp_unknown"] = float(yrs is None and req > 0)
    f["exp_ratio"] = 1.0 if req == 0 else (0.5 if yrs is None else min(1.0, yrs / req))
    f["exp_gap_years"] = 0.0 if (req == 0 or yrs is None) else max(0.0, req - yrs)
    ridx = EDU_REQ_IDX[jd["edu_req"]]
    f["edu_unknown"] = float(ridx > 0 and res["edu_level"] is None)
    f["edu_met"] = 1.0 if ridx == 0 else (0.0 if res["edu_level"] is None
                                         else float(res["edu_level"] >= ridx))
    f["edu_gap"] = 0.0 if (ridx == 0 or res["edu_level"] is None) else float(max(0, ridx - res["edu_level"]))
    f["no_mandatory_parsed"] = float(len(mand) == 0)
    f["tfidf_sim"] = float(tfidf_sim)
    comp = rubric.components(jd, dict(skills=skills, years=yrs, edu_level=res["edu_level"]))
    return {k: float(f[k]) for k in FEATURE_NAMES}, comp, analysis


def featurize(resume_text, jd_text, tfidf_sim=0.0, version="v2", ref=None):
    return featurize_full(resume_text, jd_text, tfidf_sim, version, ref)[0]
