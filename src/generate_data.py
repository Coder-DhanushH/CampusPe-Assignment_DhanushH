"""
Synthetic resume/JD pair generator.

PIPELINE
  1. make_job()        -> structured job (mandatory skill groups, preferred, years, edu)
  2. make_candidate()  -> structured candidate of one ARCHETYPE (strong, stuffer, ...)
  3. rubric_label()    -> ground-truth label from the written rubric (docs/labelling_rubric.md)
  4. render_*()        -> turn structure into messy plain text in style A, B or C
  5. split by JOB      -> no JD ever appears in two splits (prevents leakage)

IMPORTANT HONESTY NOTE
  The label is a deterministic function (plus noise) of the structured data. A model
  could in principle just re-learn this formula. We guard against that with:
    - noise on the latent score
    - held-out text style (C) and held-out job categories for testing
    - a hand-labelled gold set is planned (data/gold) but was not completed
  The columns in META_COLS are for analysis only and must NEVER be model features.

Run:  python -m src.generate_data
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src import rubric
from src.skills import (CATEGORIES, SEEN_CATEGORIES, UNSEEN_CATEGORIES,
                        SKILL_ALIASES, related_to)

REF_YEAR, REF_MONTH = 2026, 11          # "today" for date arithmetic
EVIDENCE = ["work", "project", "listed"]
EDU_NAMES = {1: "diploma", 2: "bachelor", 3: "master", 4: "phd"}
EDU_REQ_IDX = rubric.EDU_REQ_IDX

ARCHETYPES = ["strong", "partial", "weak", "unrelated", "stuffer",
              "near_miss", "too_junior", "sparse"]
ARCH_WEIGHTS = [0.22, 0.20, 0.12, 0.10, 0.08, 0.08, 0.10, 0.10]

FIRST = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Karthik", "Meera",
         "Rohan", "Divya", "Arjun", "Kavya", "Sanjay", "Neha", "Imran", "Pooja",
         "Michael", "Sarah", "David", "Emily", "Daniel", "Jessica", "Omar", "Fatima"]
LAST = ["Sharma", "Reddy", "Iyer", "Patel", "Nair", "Gupta", "Khan", "Singh",
        "Smith", "Johnson", "Brown", "Lee", "Rao", "Das", "Mehta", "Kapoor"]
COMPANIES = ["Nimbus Labs", "BrightPath Tech", "Zenith Systems", "Orbit Software",
             "Kiteworks Digital", "Lumen Analytics", "Cobalt Soft", "Pinecone Services",
             "Helios Infotech", "Quanta Works", "Vertex Solutions", "Alder Technologies"]
INSTITUTES = ["National Institute of Technology", "State Engineering College",
              "City University", "Institute of Information Technology",
              "Metropolitan University", "Regional Polytechnic"]
DEGREES = {1: ["Diploma in Computer Engineering", "Diploma in Information Technology"],
           2: ["B.Tech in Computer Science", "B.E. in Information Technology",
               "B.Sc. in Computer Science", "BCA"],
           3: ["M.Tech in Computer Science", "M.Sc. in Data Science", "MCA"],
           4: ["PhD in Computer Science"]}
PROJECT_NAMES = ["Inventory Tracker", "Chat Application", "Sales Dashboard", "Log Analyzer",
                 "Recommendation Engine", "Expense Manager", "Booking Portal",
                 "Monitoring Toolkit", "Feedback Analyzer", "Task Scheduler"]
GENERIC_BULLETS = ["Worked with the team on sprint deliverables and documentation.",
                   "Participated in code reviews and daily stand-ups.",
                   "Supported senior colleagues with testing and bug fixes."]
WORK_BULLETS = ["Built and maintained production features using {s}.",
                "Improved performance by 30% by optimizing {s} workflows.",
                "Delivered releases collaborating with cross-functional teams using {s}.",
                "Designed and implemented components with {s}.",
                "Automated manual processes using {s}, saving about 10 hours per week."]
BLURBS = ["Join a collaborative team building reliable products for customers across India.",
          "You will work in an agile team and own features from design to release.",
          "We value ownership, clear communication and continuous learning."]

META_COLS = ["archetype", "mand_cov", "pref_cov", "exp_score", "edu_score",
             "latent_score", "noisy_score", "true_years", "exp_known", "edu_known",
             "mandatory_groups", "preferred", "min_years", "edu_req",
             "cand_skills", "cand_edu", "all_mentioned", "edu_ok"]


# ----------------------------------------------------------------------------
# 1. JOB
# ----------------------------------------------------------------------------
def make_job(rng, jid, category):
    spec = CATEGORIES[category]
    seniority = rng.choices(["intern", "junior", "mid", "senior"],
                            [0.12, 0.30, 0.35, 0.23])[0]
    min_years = {"intern": 0, "junior": rng.choice([0, 1]),
                 "mid": rng.choice([2, 3]), "senior": rng.choice([5, 6])}[seniority]
    base_title = rng.choice(spec["titles"])
    title = {"intern": f"{base_title} Intern", "junior": f"Junior {base_title}",
             "mid": base_title, "senior": f"Senior {base_title}"}[seniority]

    n_mand, n_pref = rng.randint(3, 5), rng.choices([0, 2, 3], [0.12, 0.50, 0.38])[0]
    picked = rng.sample(spec["core"], n_mand + n_pref)
    mand_single, preferred = picked[:n_mand], picked[n_mand:]

    groups = []   # each group = list of alternatives; ANY ONE satisfies it ("React or Angular")
    for s in mand_single:
        alts = [a for a in sorted(related_to(s)) if a not in picked]
        if alts and rng.random() < 0.18:
            groups.append([s, rng.choice(alts)])
        else:
            groups.append([s])
    edu_req = rng.choices([None, "bachelor", "master"], [0.3, 0.55, 0.15])[0]
    return dict(jd_id=jid, category=category, title=title, company=rng.choice(COMPANIES),
                mandatory=groups, preferred=preferred, min_years=min_years,
                edu_req=edu_req, blurb=rng.choice(BLURBS))


# ----------------------------------------------------------------------------
# 2. CANDIDATE
# ----------------------------------------------------------------------------
def make_candidate(rng, job, arch):
    cat, spec = job["category"], CATEGORIES[job["category"]]
    groups, pref, min_y = job["mandatory"], job["preferred"], job["min_years"]
    job_skills = {a for g in groups for a in g} | set(pref)
    skills = {}
    hide_exp = hide_edu = False
    base = arch
    if arch == "sparse":                       # resume missing sections = MISSING INFO
        base = rng.choice(["strong", "partial"])
        hide_exp = rng.random() < 0.7
        hide_edu = (rng.random() < 0.6) or not hide_exp

    def add(s, strong=True):
        if s not in skills:
            skills[s] = rng.choices(EVIDENCE, [.6, .3, .1] if strong else [.2, .3, .5])[0]

    cand_title_cat = cat
    if base == "strong":
        pm, pp, strong = 0.96, 0.6, True
        years = min_y + rng.choice([0, 1, 2, 3])
    elif base == "partial":
        pm, pp, strong = 0.6, 0.3, True
        years = max(0, min_y + rng.choice([-2, -1, 0, 1]))
    elif base == "weak":
        pm, pp, strong = 0.2, 0.1, False
        years = rng.choice([0, 0, 1, 2, 3])
    elif base == "too_junior":
        pm, pp, strong = 0.9, 0.5, True
        years = max(0, min_y - rng.choice([2, 3, 4])) if min_y >= 2 else 0
    else:
        pm, pp, strong = 0.0, 0.0, True
        years = rng.choice([0, 1, 2, 3, 5, 8])

    if base in ("strong", "partial", "weak", "too_junior"):
        for g in groups:
            if rng.random() < pm:
                add(rng.choice(g), strong)
        for p in pref:
            if rng.random() < pp:
                add(p, strong)
        extras = [s for s in spec["core"] if s not in job_skills]
        for s in rng.sample(extras, min(len(extras), rng.randint(2, 5))):
            add(s, strong)
    elif base == "unrelated":
        other = rng.choice([c for c in CATEGORIES if c != cat])
        cand_title_cat = other
        for s in rng.sample(CATEGORIES[other]["core"], rng.randint(5, 8)):
            add(s, True)
    elif base == "stuffer":                    # lists EVERYTHING, proves nothing
        for s in sorted(job_skills | {a for g in groups for a in g}):
            skills[s] = "listed"
        years = rng.choice([0, 0, 1])
    elif base == "near_miss":                  # has the NEIGHBOURING tools, not the asked ones
        for g in groups:
            cands = set()
            for a in g:
                cands |= related_to(a)
            cands -= job_skills
            if rng.random() < 0.5:           # half the requirements met exactly
                add(rng.choice(g), True)
            elif cands:                      # the rest: only the neighbouring tool
                add(rng.choice(sorted(cands)), True)
        for s in rng.sample(spec["core"], 2):
            if s not in job_skills:
                add(s, True)
        years = min_y + rng.choice([0, 1, 2])

    # education
    req_idx = EDU_REQ_IDX[job["edu_req"]]
    edu = rng.choices([1, 2, 3, 4], [.1, .6, .25, .05])[0]
    if base == "strong" and rng.random() < 0.92:
        edu = max(edu, req_idx)

    # consistency of evidence with what the resume can actually show
    exp_known = not hide_exp
    if hide_exp:
        years = None
    if (years is not None and years == 0) or hide_exp:
        for s, e in list(skills.items()):
            if e == "work":
                skills[s] = "project" if not hide_exp else "listed"

    return dict(arch=arch, base=base, skills=skills, years=years, exp_known=exp_known,
                edu=edu, edu_known=not hide_edu, title_cat=cand_title_cat,
                name=f"{rng.choice(FIRST)} {rng.choice(LAST)}")


# ----------------------------------------------------------------------------
# 3. RUBRIC LABEL  - all rules live in src/rubric.py (shared with the predictor)
# ----------------------------------------------------------------------------
def rubric_label(rng, job, cand, noise_sd=5.0):
    c = rubric.components(job, dict(skills=cand["skills"], years=cand["years"],
                                    edu_level=cand["edu"] if cand["edu_known"] else None))
    latent = rubric.base_score(c)
    noisy = max(0.0, min(100.0, latent + rng.gauss(0, noise_sd)))   # reviewer disagreement
    score = rubric.apply_caps(noisy, c)                              # caps act on the SCORE
    return dict(label=rubric.label_from_score(score), score=score,   # label only from the score
                latent=round(latent, 1), mand=round(c["mand"], 3), pref=round(c["pref"], 3),
                exp=round(c["exp"], 3), edu=round(c["edu"], 3),
                all_mentioned=c["all_mentioned"], edu_ok=c["edu_ok"])


# ----------------------------------------------------------------------------
# 4. RENDERING TO TEXT
# ----------------------------------------------------------------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


def fmt_date(ym, style):
    y, m = ym
    if style == "A":
        return f"{MONTHS[m-1]} {y}"
    if style == "B":
        return f"{MONTHS_FULL[m-1]} {y}"
    return f"{m:02d}/{y}"


def shift(ym, months_back):
    y, m = ym
    t = y * 12 + (m - 1) - months_back
    return (t // 12, t % 12 + 1)


def surf(rng, s):
    return rng.choice(SKILL_ALIASES[s])


def join_skills(rng, skill_list):
    return [surf(rng, s) for s in skill_list]


def build_positions(rng, cand):
    """Split total experience into 1-3 dated positions (most recent first)."""
    if not cand["exp_known"] or not cand["years"]:
        return []
    months = max(3, int(round(cand["years"] * 12)))
    n = 1 if months < 18 else rng.randint(1, 3)
    cuts = sorted(rng.sample(range(1, months), n - 1)) if n > 1 else []
    durs = [b - a for a, b in zip([0] + cuts, cuts + [months])]
    end, out = (REF_YEAR, REF_MONTH), []
    for i, d in enumerate(durs):
        start = shift(end, d)
        out.append(dict(start=start, end=end, present=(i == 0 and rng.random() < 0.6)))
        end = shift(start, rng.randint(0, 2))
    return out


def render_resume(rng, cand, style):
    cs = cand["skills"]
    work = [s for s, e in cs.items() if e == "work"]
    proj = [s for s, e in cs.items() if e == "project"]
    listed_only = [s for s, e in cs.items() if e == "listed"]
    # work/project skills usually (not always) also appear in the skills section
    in_skill_sec = listed_only + [s for s in work + proj if rng.random() < 0.7]
    rng.shuffle(in_skill_sec)

    H = {"A": dict(sum="SUMMARY", sk="SKILLS", ex="EXPERIENCE", pr="PROJECTS", ed="EDUCATION"),
         "B": dict(sum="Professional Summary", sk="Technical Skills", ex="Work History",
                   pr="Academic Projects", ed="Education"),
         "C": dict(sum="Profile", sk="Core Competencies", ex="Career",
                   pr="Selected Work", ed="Qualifications")}[style]
    bullet = {"A": "- ", "B": "• ", "C": ""}[style]
    sep = {"A": ", ", "B": ", ", "C": " | "}[style]

    title = rng.choice(CATEGORIES[cand["title_cat"]]["titles"])
    name = cand["name"]
    contact = (f"{name}\n{name.split()[0].lower()}@example.com | +91 9{rng.randint(100000000, 999999999)}"
               if style != "C" else
               f"{name.upper()}\nContact: {name.split()[0].lower()}.{name.split()[1].lower()}@example.com")

    sections = {}
    # summary (only sometimes; years often only recoverable from dates)
    if rng.random() < 0.8:
        if cand["exp_known"] and cand["years"]:
            yrs = int(cand["years"])
            yphrase = f"{yrs}+ years" if style != "C" else f"{yrs} year{'s' if yrs != 1 else ''}"
            sections["sum"] = f"{title} with {yphrase} of experience delivering software solutions."
        elif cand["exp_known"]:
            sections["sum"] = f"Motivated {title.lower()} and recent graduate eager to learn."
        else:
            sections["sum"] = f"Motivated {title.lower()} with a strong interest in technology."

    if in_skill_sec:
        sections["sk"] = sep.join(join_skills(rng, in_skill_sec))

    pos = build_positions(rng, cand)
    if pos:
        lines = []
        buckets = [[] for _ in pos]
        for i, s in enumerate(work):
            buckets[i % len(pos)].append(s)
        for p, b in zip(pos, buckets):
            end = "Present" if p["present"] else fmt_date(p["end"], style)
            lines.append(f"{rng.choice(CATEGORIES[cand['title_cat']]['titles'])} | "
                         f"{rng.choice(COMPANIES)} | {fmt_date(p['start'], style)} - {end}")
            if b:
                for s in b:
                    lines.append(bullet + rng.choice(WORK_BULLETS).format(s=surf(rng, s)))
            else:
                lines.append(bullet + rng.choice(GENERIC_BULLETS))
        sections["ex"] = "\n".join(lines)

    if proj:
        n = rng.randint(1, min(3, len(proj)))
        groups = [proj[i::n] for i in range(n)]
        sections["pr"] = "\n".join(
            f"{bullet}{rng.choice(PROJECT_NAMES)}: implemented using "
            f"{', '.join(join_skills(rng, g))}." for g in groups)

    if cand["edu_known"]:
        deg = rng.choice(DEGREES[cand["edu"]])
        yrs_exp = int(cand["years"]) if cand["years"] else 0
        grad = min(REF_YEAR, REF_YEAR - yrs_exp - rng.randint(0, 2))
        sections["ed"] = f"{deg}, {rng.choice(INSTITUTES)}, {grad}"

    order = {"A": ["sum", "sk", "ex", "pr", "ed"],
             "B": ["sum", "ex", "pr", "sk", "ed"],
             "C": ["sum", "ex", "pr", "sk", "ed"]}[style]
    parts = [contact]
    for k in order:
        if k in sections:
            parts.append(f"{H[k]}\n{sections[k]}")
    return "\n\n".join(parts)


def exp_phrase(job, style, rng):
    n = job["min_years"]
    if n == 0:
        return {"A": "Freshers welcome", "B": "No prior experience required",
                "C": "no prior experience needed"}[style]
    return {"A": f"{n}+ years of experience", "B": f"at least {n} years of relevant experience",
            "C": f"a minimum of {n} yrs hands-on experience"}[style]


def edu_phrase(job, style, rng):
    r = job["edu_req"]
    if r is None:
        return rng.choice(["", "Degree not required."]) if style != "C" else \
            rng.choice(["", "Formal degree not essential."])
    if r == "bachelor":
        return {"A": "Bachelor's degree in Computer Science or a related field",
                "B": "A Bachelor's degree (B.E./B.Tech/B.Sc) is required.",
                "C": "Undergraduate degree in a technical discipline expected."}[style]
    return {"A": "Master's degree in Computer Science or a related field",
            "B": "A Master's degree (M.Tech/M.Sc/MCA) is required.",
            "C": "Postgraduate qualification expected."}[style]


def group_text(rng, g):
    if len(g) == 1:
        return surf(rng, g[0])
    return f"{surf(rng, g[0])} or {surf(rng, g[1])}"


def render_jd(rng, job, style):
    mand = [group_text(rng, g) for g in job["mandatory"]]
    pref = join_skills(rng, job["preferred"])
    e, d = exp_phrase(job, style, rng), edu_phrase(job, style, rng)
    t, c, b = job["title"], job["company"], job["blurb"]
    if style == "A":
        pb = ("\n\nNice to have:\n" + "\n".join(f"- {p}" for p in pref)) if pref else ""
        return (f"Job Title: {t}\nCompany: {c}\n\nAbout the role\n{b}\n\n"
                f"Requirements (must have):\n" + "\n".join(f"- {m}" for m in mand) + pb +
                f"\n\nExperience: {e}\nEducation: {d}")
    if style == "B":
        pb = f"Preferred skills: {', '.join(pref)} (a plus).\n" if pref else ""
        return (f"{c} is hiring a {t}.\n{b}\n\n"
                f"Required skills: {', '.join(mand)}.\n" + pb + f"We expect {e}. {d}")
    pb = f"Desirable: {'; '.join(pref)}.\n" if pref else ""
    return (f"Opening: {t} at {c}\n{b}\n\n"
            f"Essential: {'; '.join(mand)}.\n" + pb +
            f"The ideal candidate brings {e}. {d}")


# ----------------------------------------------------------------------------
# 5. BUILD DATASET
# ----------------------------------------------------------------------------
def build(seed=42, jds_per_cat=40, cands_per_jd=16):
    rng = random.Random(seed)
    rows = []
    for cat in SEEN_CATEGORIES + UNSEEN_CATEGORIES:
        for k in range(jds_per_cat):
            jid = f"{cat}_{k:03d}"
            job = make_job(rng, jid, cat)
            if cat in UNSEEN_CATEGORIES:
                split = "test_unseen"
            else:
                f = k / jds_per_cat
                split = "train" if f < 0.70 else ("val" if f < 0.85 else "test_seen")
            test = split.startswith("test")
            jd_style = "C" if test else rng.choice(["A", "B"])
            jd_text = render_jd(rng, job, jd_style)
            for j in range(cands_per_jd):
                arch = rng.choices(ARCHETYPES, ARCH_WEIGHTS)[0]
                cand = make_candidate(rng, job, arch)
                lab = rubric_label(rng, job, cand)
                r_style = "C" if test else rng.choice(["A", "B"])
                rows.append(dict(
                    pair_id=f"{jid}_{j:02d}", split=split, jd_id=jid, category=cat,
                    resume_style=r_style, jd_style=jd_style,
                    resume_text=render_resume(rng, cand, r_style), jd_text=jd_text,
                    label=lab["label"],
                    label_name=rubric.LABEL_NAMES[lab["label"]],
                    score=lab["score"],
                    # ---- analysis-only metadata (NEVER use as features) ----
                    archetype=arch, mand_cov=lab["mand"], pref_cov=lab["pref"],
                    exp_score=lab["exp"], edu_score=lab["edu"], latent_score=lab["latent"],
                    noisy_score=lab["score"], true_years=cand["years"],
                    exp_known=cand["exp_known"], edu_known=cand["edu_known"],
                    mandatory_groups=json.dumps(job["mandatory"]),
                    preferred=json.dumps(job["preferred"]),
                    min_years=job["min_years"], edu_req=job["edu_req"],
                    cand_skills=json.dumps(cand["skills"]), cand_edu=cand["edu"],
                    all_mentioned=lab["all_mentioned"], edu_ok=lab["edu_ok"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jds-per-cat", type=int, default=40)
    ap.add_argument("--cands-per-jd", type=int, default=16)
    ap.add_argument("--out", default="data/synthetic/pairs.csv")
    a = ap.parse_args()
    df = build(a.seed, a.jds_per_cat, a.cands_per_jd)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} pairs -> {a.out}")
