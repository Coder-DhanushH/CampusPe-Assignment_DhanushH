"""
Skill extraction by EXACT alias matching with safe word boundaries.

Why not fuzzy matching? Fuzzy matching confuses Java/JavaScript and Angular/React.
Rules that keep it safe:
  1. Boundary guard: an alias must not touch letters/digits/+/# on either side.
        "Java" does not match inside "JavaScript"; "SQL" not inside "MySQL".
  2. Longest alias wins and its characters are 'claimed':
        "React Native" is not also counted as "React".
  3. Short aliases (<=3 chars: ML, JS, TS, AWS) and common English words
     (Swift, Spring, Jest, Dart, REST, Mongo) are CASE-SENSITIVE.
"""
import re
from src.skills import SKILL_ALIASES

CASE_SENSITIVE_WORDS = {"swift", "spring", "jest", "dart", "rest", "mongo"}


def _build():
    entries = []
    for canon, aliases in SKILL_ALIASES.items():
        for a in aliases:
            cs = len(a) <= 3 or a.lower() in CASE_SENSITIVE_WORDS
            pat = re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(a) + r"(?![A-Za-z0-9+#])",
                             0 if cs else re.IGNORECASE)
            entries.append((a, canon, pat))
    entries.sort(key=lambda e: -len(e[0]))      # longest alias first
    return entries


_ENTRIES = _build()


def find_skills(text):
    """Return [(start, end, canonical_skill)] sorted by position."""
    claimed, out = [], []
    for _alias, canon, pat in _ENTRIES:
        for m in pat.finditer(text):
            s, e = m.span()
            if any(s < ce and e > cs for cs, ce in claimed):
                continue
            claimed.append((s, e))
            out.append((s, e, canon))
    out.sort()
    return out


def skills_in(text):
    return {c for _, _, c in find_skills(text)}


# A skill word that merely MODIFIES a job title ('Machine Learning Engineer', 'Java Developer') is the
# job's name, not a claim of skill. Used for resumes only (a JD title does describe the job).
_ROLE = re.compile(r"^\s+(?:[A-Za-z]+\s+)?(?:engineer|developer|analyst|scientist|tester|architect|"
                   r"administrator|programmer|consultant|specialist|designer)s?\b", re.IGNORECASE)


def claimed_skills(text):
    """Skills the text actually CLAIMS: skills_in() minus mentions inside a job-title phrase."""
    return {c for s, e, c in find_skills(text) if not _ROLE.match(text[e:e + 40])}
