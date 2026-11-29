"""
Safety net for requirements the skill dictionary does not know.

Problem: an unknown requirement ('patient care') is invisible to the parser. With nothing parsed,
the rubric treats the category as 'no requirements' (credit 1.0) and an unrelated candidate looks
Suitable. This module finds such requirement lines and matches their words literally in the resume.
It is a simple RULE, not part of the ML model.
"""
import re

from src.jd_parser import CUES_V2, NO_EXP, YEARS, _mode
from src.skill_extractor import find_skills
from src.text_utils import clean

FOUND_SHARE = 0.6                       # share of a line's key words that must appear in the resume
BULLET = re.compile(r"^\s*(?:[-*•>]|\d+[.)])\s*")
EDUCATION = re.compile(r"\bdegree\b|bachelor|master|diploma|graduat|\bph\.?d\b|"
                       r"\b[bm]\.?\s?(?:tech|sc|com|e)\b|\b[bm]ca\b|\bmba\b|qualification", re.I)
STOP = set("""a an and or of in on at to for with the is are be as by we you your our will must should
can have has having required requirement requirements mandatory essential minimum preferred strong good
excellent solid sound basic knowledge skill skills ability able experience experienced work working
understanding proficiency proficient familiarity familiar hands plus using use well who looking need
needs candidate candidates role job from this that their them years year least related relevant field
equivalent not no""".split())


def _words(text):
    return [w for w in re.findall(r"[a-z][a-z+#]+", text.lower()) if w not in STOP]


def _has(word, resume_words):
    return word in resume_words or word + "s" in resume_words or word.rstrip("s") in resume_words


def unlisted_requirements(jd_text, resume_text, any_bullet=False):
    """Requirement lines with no dictionary skill -> [{requirement, share, found}].
    any_bullet=True also reads bullet lines outside a 'required' section (used when the JD
    yielded no known mandatory skill at all)."""
    resume_words = set(re.findall(r"[a-z][a-z+#]+", clean(resume_text).lower()))
    out, mode = [], None
    for line in clean(jd_text).split("\n"):
        is_bullet = bool(BULLET.match(line))
        body = BULLET.sub("", line).strip()
        cue = _mode(body, CUES_V2)
        if cue:
            mode = cue
            if not is_bullet:            # 'Requirements:' header, possibly with text after the colon
                body = body.split(":", 1)[1].strip() if ":" in body else ""
        elif not is_bullet and body.endswith(":"):
            mode = None                  # a new, unrelated section
            continue
        if mode == "preferred" or not (mode == "mandatory" or (any_bullet and is_bullet)):
            continue
        if (not body or len(body.split()) > 15 or find_skills(body)
                or YEARS.search(body) or NO_EXP.search(body) or EDUCATION.search(body)):
            continue
        words = _words(body)
        if not words:
            continue
        share = sum(_has(w, resume_words) for w in words) / len(words)
        out.append(dict(requirement=body.rstrip(".;,"), share=round(share, 2),
                        found=share >= FOUND_SHARE))
    return out
