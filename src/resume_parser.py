"""
Resume parser: text -> structured dict.

Key idea (anti keyword-stuffing): every skill gets an EVIDENCE level
  work    : appears in the Experience section
  project : appears in the Projects section
  listed  : appears only in Skills/Summary (a claim, not proof)
Best level across sections wins.

Experience: sum of dated ranges (overlaps merged) -> years.
  If no dates: stated "N years of experience". If neither: 'fresher' phrases -> 0.
  Otherwise years = None  => UNKNOWN (not zero!).
"""
import re
from datetime import date

from src.skill_extractor import claimed_skills, skills_in
from src.sections import split_sections
from src.text_utils import clean

RANK = {"listed": 1, "project": 2, "work": 3}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _date(sfx):
    return (rf"(?:(?P<mon{sfx}>[A-Za-z]{{3,9}})\.?\s+(?P<ya{sfx}>\d{{4}})"
            rf"|(?P<mm{sfx}>\d{{1,2}})/(?P<yb{sfx}>\d{{4}}))")


RANGE = re.compile(_date("s") + r"\s*(?:-|to)\s*(?:(?P<pres>present|current|now|till date)|"
                   + _date("e") + ")", re.I)
YEAR_RANGE = re.compile(r"\b((?:19|20)\d{2})\s*-\s*((?:19|20)\d{2}|present|current)\b", re.I)
STATED = re.compile(r"(\d{1,2})\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:[\w-]+\s+){0,3}experience", re.I)
FRESHER = re.compile(r"\bfresher\b|recent graduate|no (?:prior |work )?experience|entry[- ]level",
                     re.I)
ACTION = re.compile(r"\b(built|developed|implemented|designed|deployed|automated|improved|"
                    r"delivered|created|maintained|using)\b", re.I)

EDU_PATTERNS = [
    (4, re.compile(r"ph\.?\s?d\b|doctorate", re.I)),
    (3, re.compile(r"\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bmca\b|\bmba\b|\bmaster", re.I)),
    (2, re.compile(r"\bb\.?\s?tech\b|\bb\.\s?e\b\.?|\bb\.?\s?sc\b|\bbca\b|\bbachelor|\bb\.?\s?com\b",
                   re.I)),
    (1, re.compile(r"\bdiploma\b", re.I)),
]


def _ym(m, sfx):
    if m.group(f"mon{sfx}"):
        mon = MONTHS.get(m.group(f"mon{sfx}")[:3].lower())
        return None if mon is None else int(m.group(f"ya{sfx}")) * 12 + mon
    mm = int(m.group(f"mm{sfx}"))
    return int(m.group(f"yb{sfx}")) * 12 + mm if 1 <= mm <= 12 else None


def extract_years(text, ref):
    """Months covered by dated ranges, overlaps merged. Returns (years|None, source)."""
    now = ref[0] * 12 + ref[1]
    spans = []
    for m in RANGE.finditer(text):
        s = _ym(m, "s")
        e = now if m.group("pres") else _ym(m, "e")
        if s is not None and e is not None and e >= s:
            spans.append((s, e))
    source = "dates"
    if not spans:                                    # year-only ranges, approximate
        for m in YEAR_RANGE.finditer(text):
            s = int(m.group(1)) * 12
            e = now if m.group(2).lower() in ("present", "current") else int(m.group(2)) * 12
            if e >= s:
                spans.append((s, e))
        source = "year_ranges"
    if spans:
        spans.sort()
        merged = [list(spans[0])]
        for s, e in spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return round(sum(e - s for s, e in merged) / 12, 2), source
    m = STATED.search(text)
    if m:
        return float(m.group(1)), "stated"
    if FRESHER.search(text):
        return 0.0, "fresher_phrase"
    return None, "unknown"


def extract_education(text):
    best = 0
    for level, pat in EDU_PATTERNS:
        if pat.search(text):
            best = max(best, level)
    return best or None


def _without_job_headers(text):
    """Job-title lines (date range, no action verb) are not skill evidence:
    'Machine Learning Engineer | Acme | Jan 2020 - Mar 2022' proves nothing about ML."""
    keep = [ln for ln in text.split("\n") if not (RANGE.search(ln) and not ACTION.search(ln))]
    return "\n".join(keep)


def parse_resume(text, version="v2", ref=None):
    ref = ref or (date.today().year, date.today().month)
    text = clean(text)
    secs = split_sections(text, version)
    structured = any(k != "header" for k in secs)

    skills = {}

    def upd(key, level):
        for s in claimed_skills(secs.get(key, "")):
            if RANK[level] > RANK.get(skills.get(s), 0):
                skills[s] = level

    upd("skills", "listed")
    upd("summary", "listed")
    upd("projects", "project")
    if "experience" in secs:
        secs["experience_skills"] = _without_job_headers(secs["experience"])
    upd("experience_skills", "work")

    if not structured:        # no recognisable headings: judge by sentence wording
        for ln in text.split("\n"):
            lvl = "project" if ACTION.search(ln) else "listed"
            for s in claimed_skills(ln):
                if RANK[lvl] > RANK.get(skills.get(s), 0):
                    skills[s] = lvl

    exp_text = secs.get("experience") or (text if not structured else "")
    years, src = extract_years(exp_text, ref)
    if years is None:
        y2, s2 = extract_years(secs.get("summary", "") + "\n" + secs.get("header", ""), ref)
        years, src = (y2, s2) if y2 is not None else (None, "unknown")
    edu = extract_education(secs.get("education") or (text if not structured else ""))

    return dict(skills=skills, n_skills=len(skills), years=years, exp_known=years is not None,
                exp_source=src, edu_level=edu, edu_known=edu is not None,
                sections=sorted(k for k in secs if k != "header"), structured=structured)
