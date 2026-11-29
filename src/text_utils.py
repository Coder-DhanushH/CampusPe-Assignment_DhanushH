"""Small text-cleaning helpers shared by all parsers."""
import re


def clean(text):
    """Normalise a raw resume/JD string. Never raises: bad input -> empty string."""
    if not isinstance(text, str):
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace("\u2013", "-").replace("\u2014", "-").replace("\u2022", "•")
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


_PHONE = re.compile(r"(?:\+?\d[\s\-().]*){8,}")


def strip_identity(text):
    """Remove the candidate's name, e-mail and phone lines. Used before TF-IDF similarity so that a
    name can never change a score (fairness: identical resumes with different names must score alike)."""
    from src.sections import _lookup                      # section headers are NOT names
    headers = set(_lookup("v2"))
    lines = clean(text).split("\n")
    out, seen_first = [], False
    for ln in lines:
        s = ln.strip()
        if not s:
            out.append(ln)
            continue
        if not seen_first:
            seen_first = True
            words = s.replace(".", " ").replace("'", " ").replace("-", " ").split()
            if (s.lower().strip(":") not in headers and 1 <= len(words) <= 4
                    and all(w.isalpha() for w in words)):
                continue                                   # first line looks like a name
        if "@" in s or _PHONE.search(s):
            continue
        out.append(ln)
    return "\n".join(out)
