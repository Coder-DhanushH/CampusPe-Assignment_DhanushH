"""
predict(resume, job_description) -> JSON-serialisable dict. The one public entry point.

  1. empty input / unreadable JD  -> 'not assessed' (score 0, flagged), never a guess
  2. parse + features + trained linear scorer + rubric caps          (src/pipeline.py)
  3. guard for requirements outside the skill dictionary             (src/requirements_guard.py)
  4. assemble matched / missing / assessments / explanation

Command line:  python -m src.predict resume.txt job.txt
"""
import json
import sys

from src import rubric
from src.jd_parser import parse_jd
from src.pipeline import _load, score_text_pair
from src.requirements_guard import unlisted_requirements

SCORE_MEANING = ("0-39 Unsuitable: weak evidence for core requirements. 40-69 Partially Suitable: "
                 "some requirements met, with gaps or unverified items. 70-100 Suitable: evidence "
                 "for every mandatory requirement. The score is not a hiring probability.")
BORDERLINE = 5.0                      # points from a threshold (about the model's mean error)


def _not_assessed(reason):
    return dict(score=0.0, label="Unsuitable", assessed=False, confidence="none",
                matched_skills=[], missing_mandatory=[], preferred_missing=[],
                experience_assessment=None, education_assessment=None,
                explanation=f"Not assessed: {reason} The score and label are placeholders, "
                            "not a judgement about the candidate.",
                warnings=[reason], score_breakdown=None, score_meaning=SCORE_MEANING)


def _cap_reasons(c):
    reasons = []
    if c["mand"] < rubric.MAND_FLOOR:
        reasons.append("very little evidence for the mandatory skills (capped at Unsuitable)")
        return reasons
    if not c["all_mentioned"]:
        reasons.append("at least one mandatory skill is not mentioned")
    if not c["edu_ok"]:
        reasons.append("the required degree is not confirmed")
    if c["exp"] < rubric.EXP_MIN_FOR_SUITABLE:
        reasons.append("required experience is not sufficiently shown")
    if c["mand"] < rubric.MAND_MIN_FOR_SUITABLE:
        reasons.append("mandatory skills have weak evidence")
    return reasons


def _breakdown(result):
    """Linear model: each feature's weight x value, in score points."""
    coef = _load()["bundle"]["model"].coefficients()
    parts = {"intercept": round(coef.pop("intercept"), 2)}
    for name, weight in coef.items():
        points = weight * result["features"][name]
        if abs(points) >= 0.005:
            parts[name] = round(points, 2)
    return dict(model_points=parts, model_score=result["raw_score"], score_after_rules=result["score"])


def predict(resume, job_description):
    if not isinstance(resume, str) or len(resume.split()) < 3:
        return _not_assessed("the resume is empty or too short.")
    if not isinstance(job_description, str) or len(job_description.split()) < 3:
        return _not_assessed("the job description is empty or too short.")

    jd = parse_jd(job_description)
    known = bool(jd["mandatory"])
    extra = unlisted_requirements(job_description, resume, any_bullet=not known)
    if not known and not extra:
        return _not_assessed("no skill requirements could be read from the job description.")

    result = score_text_pair(resume, job_description)
    _res, _jd, mand, pref, exp, edu = result["analysis"]
    comp, score = result["components"], result["score"]
    warnings, notes = [], []

    if not known:                       # model cannot be trusted: literal word coverage, never Suitable
        coverage = sum(e["share"] for e in extra) / len(extra)
        score = round(min(score, rubric.CAP_PARTIAL * coverage), 1)
        warnings.append("None of the mandatory requirements are in the skill dictionary. The score "
                        "comes from literal word matching and cannot reach Suitable.")
    elif any(not e["found"] for e in extra):
        score = min(score, rubric.CAP_PARTIAL)
        warnings.append("Some requirement lines are outside the skill dictionary and were not found.")
        notes.append("an additional requirement could not be verified")

    label = rubric.LABEL_NAMES[rubric.label_from_score(score)]
    if not jd["cue_found"]:
        warnings.append("The job description does not separate mandatory from preferred skills, "
                        "so every recognised skill was treated as mandatory.")

    matched, missing, pref_missing = [], [], []
    for kind, items in (("mandatory", mand), ("preferred", pref)):
        for i in items:
            if i["status"] == "met":
                matched.append(dict(requirement=i["requirement"], skill=i["matched"],
                                    evidence=i["evidence"], type=kind))
                continue
            entry = dict(requirement=i["requirement"], status=i["status"], reason=i["note"])
            (missing if kind == "mandatory" else pref_missing).append(entry)
    for e in extra:
        if e["found"]:
            matched.append(dict(requirement=e["requirement"], skill=e["requirement"],
                                evidence="words_found_only", type="mandatory"))
        else:
            missing.append(dict(requirement=e["requirement"], status="unknown",
                                reason="not found by literal word matching (unconfirmed)"))
    for name, a in (("experience", exp), ("education", edu)):
        if a["status"] in ("not_met", "unknown"):
            missing.append(dict(requirement=name, status=a["status"], reason=a["note"]))

    near = min(abs(score - rubric.T_PARTIAL), abs(score - rubric.T_SUITABLE))
    capped = score in (rubric.CAP_PARTIAL, rubric.CAP_UNSUITABLE)
    if warnings:
        confidence = "low"
    elif near < BORDERLINE and not capped:
        confidence = "borderline"
    else:
        confidence = "normal"

    total = len(mand)
    parts = [f"{label} ({score}/100)."]
    if total:
        met = sum(i["status"] == "met" for i in mand)
        listed = [i["requirement"] for i in mand if i["evidence"] == "listed_only"]
        absent = [i["requirement"] for i in mand
                  if i["status"] != "met" and i["evidence"] != "listed_only"]
        parts.append(f"{met} of {total} recognised mandatory skills are backed by work or project evidence.")
        if listed:
            parts.append(f"Listed but unproven: {', '.join(listed)}.")
        if absent:
            parts.append(f"Not found in the resume (unconfirmed, not proof of absence): {', '.join(absent)}.")
    if extra:
        found = sum(e["found"] for e in extra)
        parts.append(f"{found} of {len(extra)} other requirement lines matched by words only.")
    parts.append(f"Experience: {exp['status'].replace('_', ' ')} ({exp['note']}).")
    parts.append(f"Education: {edu['status'].replace('_', ' ')} ({edu['note']}).")
    reasons = _cap_reasons(comp) + notes if known else []
    if reasons and label != "Suitable":
        parts.append(f"Suitable is ruled out because {'; '.join(reasons)}.")
    if confidence == "borderline":
        parts.append("The score is close to a label boundary, so review this case manually.")

    return dict(score=float(score), label=label, assessed=True, confidence=confidence,
                matched_skills=matched, missing_mandatory=missing, preferred_missing=pref_missing,
                experience_assessment=exp, education_assessment=edu,
                explanation=" ".join(parts), warnings=warnings,
                score_breakdown=_breakdown(result) if known else None,
                score_meaning=SCORE_MEANING)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m src.predict resume.txt job.txt")
    texts = [open(p, encoding="utf-8", errors="replace").read() for p in sys.argv[1:]]
    print(json.dumps(predict(*texts), indent=2))
