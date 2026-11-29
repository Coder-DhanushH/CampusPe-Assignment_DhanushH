"""
THE RUBRIC, IN ONE PLACE. Used by:
  - the data generator (to create ground-truth labels)
  - the hand-formula baseline
  - the rule layer that sits after the ML model (caps)
Because all three call the same functions, they cannot disagree.

Inputs have one neutral shape:
  job  = {mandatory: [[alt, alt], ...], preferred: [skill, ...], min_years: int|None, edu_req: None|'bachelor'|'master'}
  cand = {skills: {skill: 'work'|'project'|'listed'}, years: float|None, edu_level: int|None}
  (None = unknown. 'edu_level': 1 diploma, 2 bachelor, 3 master, 4 phd)

RULES
  R1 A category with NO requirements scores 1.0 (no preferred skills, no min years, no degree).
  R2 Unknown information gets neutral credit ONLY when something is required
     (unknown years: 0.5, unknown degree: 0.6).
  R3 Score = 100 * (0.55*mandatory + 0.15*preferred + 0.20*experience + 0.10*education).
  R4 Caps (applied to the SCORE, so score and label can never disagree):
       mandatory credit < 0.35                                      -> score <= 39.9 (Unsuitable)
       NOT (every mandatory requirement mentioned [one 'or' alternative
            is enough] AND required degree confirmed met
            AND experience credit >= 0.7
            AND mandatory credit >= 0.7 [mentions must be backed by evidence,
                                         so listing every skill is not enough])  -> score <= 69.9
  R5 Label comes ONLY from the final rounded score: <40 Unsuitable, 40-69.9 Partial, >=70 Suitable.
"""
from src.skills import related_to

CREDIT = {"work": 1.0, "project": 0.8, "listed": 0.4}
RELATED_STRONG, RELATED_WEAK = 0.4, 0.2     # related skill with work/project proof vs only listed
WEIGHTS = {"mand": 0.55, "pref": 0.15, "exp": 0.20, "edu": 0.10}
T_PARTIAL, T_SUITABLE = 40.0, 70.0
CAP_UNSUITABLE, CAP_PARTIAL = 39.9, 69.9
UNKNOWN_EXP, UNKNOWN_EDU = 0.5, 0.6
MAND_FLOOR, MAND_MIN_FOR_SUITABLE, EXP_MIN_FOR_SUITABLE = 0.35, 0.7, 0.7
EDU_REQ_IDX = {None: 0, "bachelor": 2, "master": 3}
LABEL_NAMES = ["Unsuitable", "Partially Suitable", "Suitable"]


def skill_credit(skills, s):
    ev = skills.get(s)
    if ev:
        return CREDIT[ev]
    rel = [skills[r] for r in sorted(related_to(s)) if r in skills]
    if rel:
        best = max(CREDIT[e] for e in rel)
        return RELATED_STRONG if best >= CREDIT["project"] else RELATED_WEAK
    return 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 1.0          # R1: nothing required -> 1.0


def components(job, cand):
    skills, years, edu_level = cand["skills"], cand.get("years"), cand.get("edu_level")
    groups, pref = job["mandatory"], job["preferred"]
    req_years = job.get("min_years") or 0
    req_edu = EDU_REQ_IDX[job.get("edu_req")]

    mand = _mean([max(skill_credit(skills, a) for a in g) for g in groups])
    pref_c = _mean([skill_credit(skills, p) for p in pref])

    if req_years == 0:
        exp = 1.0                                     # R1 (even if candidate years unknown)
    elif years is None:
        exp = UNKNOWN_EXP                             # R2
    else:
        exp = min(1.0, years / req_years)

    if req_edu == 0:
        edu = 1.0                                     # R1
    elif edu_level is None:
        edu = UNKNOWN_EDU                             # R2
    elif edu_level >= req_edu:
        edu = 1.0
    elif edu_level == req_edu - 1:
        edu = 0.4
    else:
        edu = 0.0

    return dict(
        mand=mand, pref=pref_c, exp=exp, edu=edu,
        all_mentioned=all(any(a in skills for a in g) for g in groups),   # vacuously True if none
        edu_ok=(req_edu == 0 or (edu_level is not None and edu_level >= req_edu)))


def base_score(c):
    return 100.0 * sum(WEIGHTS[k] * c[k] for k in WEIGHTS)


def cap_value(c):
    if c["mand"] < MAND_FLOOR:
        return CAP_UNSUITABLE
    if not (c["all_mentioned"] and c["edu_ok"] and c["exp"] >= EXP_MIN_FOR_SUITABLE
            and c["mand"] >= MAND_MIN_FOR_SUITABLE):
        return CAP_PARTIAL
    return None


def apply_caps(score, c):
    s = min(100.0, max(0.0, float(score)))
    cap = cap_value(c)
    if cap is not None:
        s = min(s, cap)
    return round(s, 1)


def label_from_score(score):
    s = round(float(score), 1)
    return 0 if s < T_PARTIAL else (1 if s < T_SUITABLE else 2)
