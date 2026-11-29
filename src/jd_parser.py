"""
Job-description parser: text -> mandatory skill groups, preferred skills,
min years, education requirement.

Mandatory vs preferred is decided by CUE WORDS on header/lines; the mode persists
until the next cue. "X or Y" between two skills becomes ONE group (either satisfies).
If the JD contains no cue at all, every skill is treated as mandatory
(flag cue_found=False) because we cannot tell them apart.
"""
import re
from functools import lru_cache

from src.skill_extractor import find_skills
from src.text_utils import clean

CUES_V1 = {"preferred": ["nice to have", "preferred", "a plus"],
           "mandatory": ["must have", "required", "requirements"]}
CUES_V2 = {"preferred": CUES_V1["preferred"] + ["desirable", "bonus", "good to have", "ideally",
                                                "advantage", "optional"],
           "mandatory": CUES_V1["mandatory"] + ["essential", "mandatory", "must", "minimum"]}

YEARS = re.compile(r"(\d{1,2})\+?\s*(?:years?|yrs?)\b", re.I)
NO_EXP = re.compile(r"\bfreshers?\b|no prior experience|no experience", re.I)
EDU_NOT_REQ = re.compile(r"(degree|qualification)[^.\n]{0,25}not (?:required|essential|needed)", re.I)
EDU_MASTER = re.compile(r"master|postgraduate|m\.?\s?tech|m\.?\s?sc\b|\bmca\b", re.I)
EDU_BACH = re.compile(r"bachelor|undergraduate|b\.?\s?tech|b\.\s?e\b|b\.?\s?sc\b|\bdegree\b", re.I)


COMPANY = re.compile(r"\b(in business|founded|since|our company|company|we have been|serving)\b", re.I)


def _about_company(line):
    """'We have been in business for 25 years' is not an experience requirement."""
    return bool(COMPANY.search(line)) and "experience" not in line.lower()


def _mode(line, cues):
    low = line.lower()
    if any(c in low for c in cues["preferred"]):
        return "preferred"
    if any(c in low for c in cues["mandatory"]):
        return "mandatory"
    return None


def _groups(line, spans):
    """Merge 'A or B' neighbours into one group."""
    groups, cur, prev_end = [], [], None
    for s, e, c in spans:
        if cur and re.fullmatch(r"\s+or\s+", line[prev_end:s], re.I) and c not in cur:
            cur.append(c)
        else:
            if cur:
                groups.append(cur)
            cur = [c]
        prev_end = e
    if cur:
        groups.append(cur)
    return groups


@lru_cache(maxsize=4096)
def _parse_jd_cached(text, version):
    cues = CUES_V1 if version == "v1" else CUES_V2
    mand, pref, untagged = [], [], []
    mode, cue_found = None, False
    for line in text.split("\n"):
        m = _mode(line, cues)
        if m:
            mode, cue_found = m, True
        if re.match(r"\s*(experience|education)\b", line, re.I):
            mode = None
        spans = find_skills(line)
        if not spans:
            continue
        target = {"mandatory": mand, "preferred": pref}.get(mode, untagged)
        target.extend(_groups(line, spans))
    if not cue_found:
        mand, untagged = mand + untagged, []
    else:
        pass            # cued JD: skills outside any cued section (title, about text) are ignored
    seen, mand_out = set(), []
    for g in mand:
        k = frozenset(g)
        if k not in seen:
            seen.add(k)
            mand_out.append(g)
    mand_skills = {s for g in mand_out for s in g}
    pref_out, seen_p = [], set()
    for g in pref:
        for s in g:
            if s not in mand_skills and s not in seen_p:
                seen_p.add(s)
                pref_out.append(s)

    ym = next((m for ln in text.split("\n") if not _about_company(ln)
               for m in [YEARS.search(ln)] if m), None)
    min_years = int(ym.group(1)) if ym else (0 if NO_EXP.search(text) else None)
    if EDU_NOT_REQ.search(text):
        edu = None
    elif EDU_MASTER.search(text):
        edu = "master"
    elif EDU_BACH.search(text):
        edu = "bachelor"
    else:
        edu = None
    return dict(mandatory=mand_out, preferred=pref_out, min_years=min_years, edu_req=edu,
                cue_found=cue_found)


def parse_jd(text, version="v2"):
    return _parse_jd_cached(clean(text), version)
