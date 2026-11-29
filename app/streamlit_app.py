"""Run from the project root:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pdf_utils import extract_pdf_text          # noqa: E402
from src.pipeline import model_available            # noqa: E402
from src.predict import predict                     # noqa: E402

st.set_page_config(page_title="Candidate-Job Match", layout="wide")
st.title("Candidate-Job Match")
if not model_available():
    st.error("No trained model found. Run the training commands in the README first.")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    upload = st.file_uploader("Upload a PDF", type=["pdf"])
    pdf_text = ""
    if upload is not None:
        pdf_text, error = extract_pdf_text(upload)
        if error:
            st.warning(error)
        else:
            with st.expander("Text extracted from the PDF (check it)"):
                st.text(pdf_text)
    typed = st.text_area("Or paste resume text (used when no PDF text is available)", height=300)
with right:
    st.subheader("Job description")
    jd = st.text_area("Paste the job description", height=420)

if st.button("Evaluate", type="primary"):
    out = predict(pdf_text or typed, jd)
    st.divider()
    if not out["assessed"]:
        st.error(out["explanation"])
    else:
        a, b, c = st.columns(3)
        a.metric("Matching score", f"{out['score']} / 100")
        b.metric("Suitability", out["label"])
        c.metric("Confidence", out["confidence"])
        for w in out["warnings"]:
            st.warning(w)
        st.subheader("Explanation")
        st.write(out["explanation"])

        st.subheader("Matched skills")
        if out["matched_skills"]:
            st.table(out["matched_skills"])
        else:
            st.write("No requirement is backed by evidence.")
        st.subheader("Missing or unverified mandatory requirements")
        st.caption("unknown = cannot be confirmed from the resume. not_met = confirmed gap.")
        if out["missing_mandatory"]:
            st.table(out["missing_mandatory"])
        else:
            st.write("None.")

        x, y = st.columns(2)
        for col, title, key in ((x, "Experience", "experience_assessment"),
                                (y, "Qualification", "education_assessment")):
            col.subheader(title)
            col.write(f"**{out[key]['status'].replace('_', ' ')}**: {out[key]['note']}")
        if out["preferred_missing"]:
            with st.expander("Preferred skills not confirmed"):
                st.table(out["preferred_missing"])
    st.caption(out["score_meaning"])
    with st.expander("Full JSON output"):
        st.json(out)
    st.download_button("Download JSON", json.dumps(out, indent=2), "prediction.json")
