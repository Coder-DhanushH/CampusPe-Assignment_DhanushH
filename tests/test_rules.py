"""Tests for the rubric rules (shared by generator, hand formula and the model's rule layer)."""
import random
import pytest

from src import rubric
from src.features import check_group, featurize, analyse_pair
from src.generate_data import build

REF = (2026, 11)
JOB = dict(mandatory=[["python"], ["sql"], ["react", "angular"]], preferred=["docker"],
           min_years=2, edu_req="bachelor")
FULL = dict(skills={"python": "work", "sql": "work", "angular": "work", "docker": "work"},
            years=4.0, edu_level=2)


def final(job, cand, noise=0.0):
    c = rubric.components(job, cand)
    s = rubric.apply_caps(rubric.base_score(c) + noise, c)
    return s, rubric.label_from_score(s), c


# ---- rule: skills are never 'not_met' ------------------------------------
def test_absent_skill_is_unknown_even_in_a_detailed_resume():
    res = dict(skills={"python": "work", "sql": "work", "docker": "project", "git": "listed"})
    r = check_group(["kubernetes"], res)
    assert r["status"] == "unknown" and r["evidence"] == "none"
    assert "not a confirmed mismatch" in r["note"]


def test_no_skill_status_is_ever_not_met():
    for skills in [{}, {"python": "listed"}, {"react": "work"}, {"a": "work"}]:
        for g in (["python"], ["react", "angular"], ["kubernetes"]):
            assert check_group(g, dict(skills=skills))["status"] in ("met", "unknown")


def test_not_met_only_with_evidence_of_a_gap():
    jd = "Required skills: Python.\nExperience: 5+ years\nEducation: Master's degree"
    resume = ("Jo\nSKILLS\nPython, SQL, Git, Docker\n\nEXPERIENCE\nDev | X | Jan 2025 - Present\n"
              "- Built things using Python.\n\nEDUCATION\nB.Tech in Computer Science, Uni, 2020")
    _, _, mand, _, exp, edu = analyse_pair(resume, jd, ref=REF)
    assert exp["status"] == "not_met" and edu["status"] == "not_met"   # dated / degree evidence
    assert mand[0]["status"] == "met"


# ---- rule: Suitable gates --------------------------------------------------
def test_perfect_candidate_can_be_suitable():
    s, label, _ = final(JOB, FULL)
    assert label == 2 and s >= 70


def test_suitable_requires_every_mandatory_skill_mentioned():
    cand = dict(FULL, skills={"python": "work", "angular": "work", "docker": "work"})   # sql missing
    s, label, c = final(JOB, cand)
    assert not c["all_mentioned"] and s <= 69.9 and label != 2


def test_one_or_alternative_is_enough():
    cand = dict(FULL, skills={"python": "work", "sql": "work", "react": "work"})        # react, no angular
    assert rubric.components(JOB, cand)["all_mentioned"]
    assert final(JOB, cand)[1] == 2


def test_related_skill_does_not_count_as_mentioned():
    job = dict(JOB, mandatory=[["react"], ["python"], ["sql"]])
    cand = dict(FULL, skills={"angular": "work", "python": "work", "sql": "work"})       # angular != react
    assert not rubric.components(job, cand)["all_mentioned"]
    assert final(job, cand)[1] != 2


@pytest.mark.parametrize("edu_level", [None, 1])        # unknown degree, or below requirement
def test_suitable_requires_required_education_met(edu_level):
    s, label, c = final(JOB, dict(FULL, edu_level=edu_level))
    assert not c["edu_ok"] and s <= 69.9 and label != 2


def test_education_not_required_does_not_block_suitable():
    assert final(dict(JOB, edu_req=None), dict(FULL, edu_level=None))[1] == 2


def test_listing_every_skill_without_proof_is_not_suitable():
    stuffed = dict(skills={s: "listed" for s in ["python", "sql", "react", "docker"]}, years=4.0, edu_level=2)
    s, label, c = final(JOB, stuffed)
    assert c["all_mentioned"] and label != 2


def test_very_low_mandatory_coverage_is_capped_unsuitable():
    s, label, _ = final(JOB, dict(skills={"docker": "work"}, years=10, edu_level=3), noise=+30)
    assert s <= 39.9 and label == 0


# ---- rule: score and label never contradict --------------------------------
def test_threshold_boundaries():
    assert [rubric.label_from_score(x) for x in (0, 39.9, 40, 69.9, 70, 100)] == [0, 0, 1, 1, 2, 2]


def test_caps_never_create_a_contradiction_on_random_inputs():
    rng = random.Random(0)
    skills_pool = ["python", "sql", "react", "angular", "docker", "git"]
    for _ in range(3000):
        cand = dict(skills={s: rng.choice(["work", "project", "listed"])
                            for s in rng.sample(skills_pool, rng.randint(0, 6))},
                    years=rng.choice([None, 0, 1, 3, 8]), edu_level=rng.choice([None, 1, 2, 3, 4]))
        job = dict(mandatory=rng.sample([["python"], ["sql"], ["react", "angular"], ["docker"]], rng.randint(0, 4)),
                   preferred=rng.sample(["git", "docker"], rng.randint(0, 2)),
                   min_years=rng.choice([None, 0, 2, 5]), edu_req=rng.choice([None, "bachelor", "master"]))
        c = rubric.components(job, cand)
        s = rubric.apply_caps(rng.uniform(-20, 130), c)
        assert 0 <= s <= 100
        lab = rubric.label_from_score(s)
        cap = rubric.cap_value(c)
        if cap is not None:
            assert s <= cap                                 # cap applies to the score ...
            assert lab <= (0 if cap == rubric.CAP_UNSUITABLE else 1)   # ... hence to the label
        assert lab == (0 if s < 40 else 1 if s < 70 else 2)


# ---- rule: a category with no requirements scores 1.0 ----------------------
def test_empty_categories_score_one():
    c = rubric.components(dict(mandatory=[], preferred=[], min_years=None, edu_req=None),
                          dict(skills={}, years=None, edu_level=None))
    assert c["mand"] == c["pref"] == c["exp"] == c["edu"] == 1.0


def test_unknown_years_get_neutral_credit_only_when_experience_is_required():
    assert rubric.components(dict(JOB, min_years=0), dict(FULL, years=None))["exp"] == 1.0
    assert rubric.components(dict(JOB, min_years=3), dict(FULL, years=None))["exp"] == rubric.UNKNOWN_EXP


def test_no_preferred_skills_scores_one_in_features_too():
    f = featurize("Jo\nSKILLS\nPython, SQL, Git", "Required skills: Python.\nExperience: 1+ years", ref=REF)
    assert f["pref_verified"] == 1.0 and f["pref_mentioned"] == 1.0


# ---- the generated dataset obeys the same rules ----------------------------
def test_generated_dataset_obeys_rules():
    df = build(seed=5, jds_per_cat=6, cands_per_jd=8)
    assert (df.score.map(rubric.label_from_score) == df.label).all()
    suit = df[df.label == 2]
    assert suit.all_mentioned.all() and suit.edu_ok.all()
    assert (suit.exp_score >= 0.7).all() and (suit.mand_cov >= 0.7).all()
    assert (df[df.preferred == "[]"].pref_cov == 1.0).all()
    assert (df[df.min_years == 0].exp_score == 1.0).all()
