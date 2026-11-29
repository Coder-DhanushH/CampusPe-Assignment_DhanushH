import io
import json

import pytest

from src.pdf_utils import extract_pdf_text
from src.pipeline import model_available
from src.predict import predict

pytestmark = pytest.mark.skipif(not model_available(), reason="train the model first")

DEV = ("Experience\nDeveloper | Jan 2020 - Present\nBuilt APIs using Python and SQL\n"
       "Education\nB.Tech\n")
CLERK = ("Experience\nClerk | Jan 2018 - Present\nFiled documents and answered calls\n"
         "Education\nB.Com\n")
PY_JD = "Requirements:\n- Python\n- SQL\n- 2+ years experience\n- Bachelor's degree"
NURSE_JD = ("Staff Nurse\nRequirements:\n- Registered nursing licence\n- 2 years ICU experience\n"
            "- Patient care and medication administration")


def test_output_is_json_with_all_fields():
    out = predict(DEV, PY_JD)
    json.dumps(out)
    for key in ("score", "label", "matched_skills", "missing_mandatory",
                "experience_assessment", "education_assessment", "explanation"):
        assert key in out
    assert out["label"] == "Suitable" and 0 <= out["score"] <= 100


@pytest.mark.parametrize("resume,jd", [("", ""), ("", PY_JD), (DEV, ""), (None, 5),
                                       (DEV, "we are a great team come join")])
def test_unusable_input_is_not_assessed(resume, jd):
    out = predict(resume, jd)
    json.dumps(out)
    assert out["assessed"] is False and out["label"] != "Suitable"


def test_unrelated_candidate_for_unfamiliar_job_is_not_suitable():
    out = predict(CLERK, NURSE_JD)
    assert out["label"] == "Unsuitable" and out["confidence"] == "low"
    assert all(m["status"] == "unknown" for m in out["missing_mandatory"])


def test_unfamiliar_requirements_found_by_words_never_reach_suitable():
    nurse = ("Experience\nNurse | Jan 2019 - Present\nRegistered nursing licence holder. "
             "Patient care and medication administration in ICU\n")
    out = predict(nurse, NURSE_JD)
    assert out["label"] == "Partially Suitable"


def test_unknown_extra_requirement_blocks_suitable():
    out = predict(DEV, PY_JD + "\n- Forklift operating licence")
    assert out["label"] == "Partially Suitable"


def test_company_age_is_not_an_experience_requirement():
    jd = "We have been in business for 25 years.\nRequirements:\n- Python\n- 1+ years experience"
    assert predict(DEV, jd)["experience_assessment"]["required_years"] == 1


def test_missing_skill_is_unknown_not_mismatch():
    out = predict(CLERK, PY_JD)
    assert {m["status"] for m in out["missing_mandatory"] if m["requirement"] in ("python", "sql")} == {"unknown"}


def test_bad_pdf_returns_message():
    text, error = extract_pdf_text(io.BytesIO(b"not a pdf"))
    assert text == "" and error


def test_pdf_text_is_extracted():
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(50, 750, "Built APIs using Python")
    c.save()
    buf.seek(0)
    text, error = extract_pdf_text(buf)
    assert error is None and "Python" in text
