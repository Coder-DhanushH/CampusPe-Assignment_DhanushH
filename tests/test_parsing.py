"""Edge-case tests for the parsers. Run: pytest -q"""
from src.skill_extractor import skills_in
from src.jd_parser import parse_jd
from src.resume_parser import parse_resume, extract_years
from src.features import featurize, analyse_pair

REF = (2026, 11)


def test_java_is_not_javascript():
    assert skills_in("Experienced in JavaScript and React") == {"javascript", "react"}
    assert skills_in("Java developer") == {"java"}


def test_sql_not_inside_mysql_or_postgresql():
    assert skills_in("MySQL and PostgreSQL") == {"mysql", "postgresql"}


def test_react_native_not_react():
    assert skills_in("Built apps with React Native") == {"react native"}


def test_short_aliases_are_case_sensitive():
    assert "javascript" in skills_in("Wrote JS code")
    assert skills_in("I like to swift through lists") == set()
    assert skills_in("Developed iOS apps in Swift") == {"ios", "swift"}


def test_jd_or_group_is_one_requirement():
    jd = parse_jd("Required skills: React or Angular, Python.\nPreferred skills: Docker (a plus).")
    assert ["react", "angular"] in jd["mandatory"] and ["python"] in jd["mandatory"]
    assert jd["preferred"] == ["docker"]


def test_degree_not_required():
    assert parse_jd("Required: Python.\nDegree not required.")["edu_req"] is None


def test_overlapping_jobs_are_merged():
    txt = "Dev | A | Jan 2020 - Dec 2021\nDev | B | Jun 2021 - Dec 2022"
    yrs, _ = extract_years(txt, REF)
    assert abs(yrs - 3.0) < 0.1          # 36 months merged, not 42


def test_present_uses_reference_date():
    yrs, _ = extract_years("Dev | A | Nov 2024 - Present", REF)
    assert abs(yrs - 2.0) < 0.1


def test_missing_experience_is_unknown_not_zero():
    r = parse_resume("Jane\nSKILLS\nPython, SQL, Docker", "v2", REF)
    assert r["years"] is None and r["exp_known"] is False


def test_stuffed_skills_are_unverified():
    r = parse_resume("Jane\n\nSKILLS\nPython, SQL, Docker, Kubernetes", "v2", REF)
    assert set(r["skills"].values()) == {"listed"}


def test_empty_and_garbage_input_do_not_crash():
    for bad in ["", "   ", None, "!!!???", "a" * 5000]:
        f = featurize(bad, bad)
        assert all(isinstance(v, float) for v in f.values())


def test_name_and_gender_do_not_change_features():
    jd = "Required skills: Python, SQL.\nExperience: 2+ years"
    base = "{n}\nSKILLS\nPython, SQL, Pandas\n\nEXPERIENCE\nDev | X | Jan 2022 - Present\n- Built tools using Python."
    a = featurize(base.format(n="Priya Sharma"), jd, ref=REF)
    b = featurize(base.format(n="Michael Smith"), jd, ref=REF)
    assert a == b


def test_missing_vs_mismatch_statuses():
    jd = "Required skills: Python, Kubernetes.\nExperience: 3+ years\nEducation: Bachelor's degree"
    # sparse resume: nothing can be confirmed -> everything unknown
    sparse = "Jane\nSKILLS\nPython"
    _, _, mand, _, exp, edu = analyse_pair(sparse, jd, ref=REF)
    status = {m["requirement"]: m["status"] for m in mand}
    assert status["kubernetes"] == "unknown" and exp["status"] == "unknown" and edu["status"] == "unknown"
    # detailed resume: the skill is STILL unknown (absence is not evidence);
    # experience and education are CONFIRMED gaps (dated years / degree found, both too low)
    detailed = ("Jane\nSKILLS\nPython, SQL, Docker, Git\n\nEXPERIENCE\nDev | X | Jan 2025 - Present\n"
                "- Built services using Python and Docker.\n\nEDUCATION\nDiploma in IT, Poly, 2020")
    _, _, mand, _, exp, edu = analyse_pair(detailed, jd, ref=REF)
    status = {m["requirement"]: m["status"] for m in mand}
    assert status["kubernetes"] == "unknown"
    assert exp["status"] == "not_met" and edu["status"] == "not_met"


# ---- job titles are not skill claims (resume side) ----------------------------------------
def test_skill_in_a_job_title_is_not_a_claim():
    r = parse_resume("Jo\n\nSUMMARY\nMachine Learning Engineer with 3+ years of experience.\n\nSKILLS\nSQL", "v2", REF)
    assert "machine learning" not in r["skills"] and r["skills"].get("sql") == "listed"


def test_real_skill_claims_next_to_role_words_still_count():
    r = parse_resume("Jo\n\nSKILLS\nJava, Python\n\nEXPERIENCE\nDev | X | Jan 2024 - Present\n- Built APIs using Java.", "v2", REF)
    assert r["skills"] == {"java": "work", "python": "listed"}


def test_java_developer_title_does_not_prove_java():
    r = parse_resume("Jo\n\nSUMMARY\nJava Developer seeking new roles.", "v2", REF)
    assert "java" not in r["skills"]
