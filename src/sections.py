"""
Resume section detection by header lines.

Two header vocabularies, kept so the improvement is measurable:
  v1 = only the headings I saw while designing (styles A and B)
  v2 = adds standard resume synonyms (Profile, Core Competencies, Career, ...)
"""

HEADERS_V1 = {
    "summary": ["summary", "professional summary"],
    "skills": ["skills", "technical skills"],
    "experience": ["experience", "work history"],
    "projects": ["projects", "academic projects"],
    "education": ["education"],
}
HEADERS_V2 = {
    "summary": HEADERS_V1["summary"] + ["profile", "objective", "career objective",
                                        "about me", "about"],
    "skills": HEADERS_V1["skills"] + ["core competencies", "key skills", "tech stack",
                                      "technologies", "skill set", "competencies"],
    "experience": HEADERS_V1["experience"] + ["career", "work experience", "employment history",
                                              "professional experience", "employment",
                                              "internships"],
    "projects": HEADERS_V1["projects"] + ["selected work", "personal projects", "project work",
                                          "key projects", "portfolio"],
    "education": HEADERS_V1["education"] + ["qualifications", "academic background",
                                            "academics", "education and training"],
}


def _lookup(version):
    table = HEADERS_V1 if version == "v1" else HEADERS_V2
    return {h: sec for sec, hs in table.items() for h in hs}


def split_sections(text, version="v2"):
    """-> dict section_name -> text. Text before the first header is 'header'."""
    look = _lookup(version)
    cur, buf = "header", {"header": []}
    for ln in text.split("\n"):
        key = ln.strip().strip(":").strip("-•# ").lower()
        sec = look.get(key) if 0 < len(key) < 40 else None
        if sec:
            cur = sec
            buf.setdefault(cur, [])
        else:
            buf[cur].append(ln)
    return {k: "\n".join(v).strip() for k, v in buf.items() if "\n".join(v).strip()}
