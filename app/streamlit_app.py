"""Run from the project root:  streamlit run app/streamlit_app.py

Only presentation lives here; every result comes from src.predict.predict().
"""
import json
import sys
from html import escape                 # user text is escaped before it goes into HTML
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pdf_utils import extract_pdf_text          # noqa: E402
from src.pipeline import model_available            # noqa: E402
from src.predict import predict                     # noqa: E402

SAMPLE_RESUME = """Experience
Developer | Jan 2022 - Present
Built REST APIs using Python
Skills
Python, SQL
Education
B.Tech"""
SAMPLE_JD = """Requirements:
- Python
- SQL
- Docker
- 2+ years experience
- Bachelor's degree"""

# label / status -> (text colour, background colour)
COLOURS = {"Suitable": ("#067647", "#DCFAE6"), "Partially Suitable": ("#93540A", "#FEF0C7"),
           "Unsuitable": ("#B42318", "#FEE4E2"), "met": ("#067647", "#DCFAE6"),
           "not_met": ("#B42318", "#FEE4E2"), "unknown": ("#93540A", "#FEF0C7"),
           "not_specified": ("#475467", "#EAECF0"),
           "words_found": ("#93540A", "#FEF0C7")}
FEATURE_LABELS = {"intercept": "Starting points", "mand_verified": "Mandatory skills: proven",
                  "mand_mentioned": "Mandatory skills: mentioned",
                  "mand_signal": "Mandatory skills: any related signal",
                  "pref_verified": "Preferred skills: proven",
                  "pref_mentioned": "Preferred skills: mentioned", "exp_ratio": "Experience",
                  "exp_gap_years": "Experience gap", "edu_met": "Education met",
                  "edu_gap": "Education gap"}

CSS = """<style>
.block-container {max-width: 1150px; padding-top: 4.5rem;}
.hero {background: linear-gradient(120deg,#312E81,#4F46E5 60%,#7C3AED); border-radius: 18px;
       padding: 28px 32px; color: #fff; margin-bottom: 22px;}
.hero h1 {color:#fff; margin:0; padding:0; font-size: 2rem;}
.hero p {margin: 6px 0 0; opacity: .9;}
.card {background:#fff; border:1px solid #E4E7EC; border-radius:14px; padding:16px 18px;
       margin-bottom:12px; box-shadow:0 1px 3px rgba(16,24,40,.06);}
.result {display:flex; gap:28px; align-items:center; flex-wrap:wrap;}
.ring {width:140px; height:140px; border-radius:50%; display:flex; align-items:center;
       justify-content:center; flex-shrink:0;}
.hole {width:110px; height:110px; border-radius:50%; background:#fff; display:flex;
       flex-direction:column; align-items:center; justify-content:center;}
.hole b {font-size:2rem; line-height:1.1;} .hole span {color:#667085; font-size:.8rem;}
.badge {display:inline-block; border-radius:999px; padding:3px 12px; font-weight:600;
        font-size:.85rem; margin-right:8px;}
.row {display:flex; justify-content:space-between; gap:12px; align-items:flex-start;}
.muted {color:#667085; font-size:.87rem;}
.track {background:#EEF0F6; border-radius:6px; height:9px; margin:4px 0 12px;}
.fill {background:#4F46E5; border-radius:6px; height:9px;}
</style>"""


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def badge(text, key):
    fg, bg = COLOURS[key]
    return f'<span class="badge" style="color:{fg};background:{bg}">{escape(text)}</span>'


def card(title, status, note):
    html(f'<div class="card"><div class="row"><b>{escape(title)}</b>'
         f'{badge(status.replace("_", " "), status)}</div>'
         f'<div class="muted">{escape(note)}</div></div>')


def load_sample():
    st.session_state.resume_text = SAMPLE_RESUME
    st.session_state.jd_text = SAMPLE_JD


def show_result(out):
    if not out["assessed"]:
        st.error(out["explanation"])
        return
    colour = COLOURS[out["label"]][0]
    mandatory_met = [m for m in out["matched_skills"] if m["type"] == "mandatory"]
    html(f'<div class="card result">'
         f'<div class="ring" style="background:conic-gradient({colour} {out["score"]}%, #EEF0F6 0)">'
         f'<div class="hole"><b>{out["score"]:g}</b><span>out of 100</span></div></div>'
         f'<div style="flex:1;min-width:260px">{badge(out["label"], out["label"])}'
         f'<span class="muted">Confidence: <b>{escape(out["confidence"])}</b></span>'
         f'<p style="margin:12px 0 0">{escape(out["explanation"])}</p></div></div>')
    for w in out["warnings"]:
        st.warning(w)

    a, b, c = st.columns(3)
    a.metric("Mandatory matched", len(mandatory_met), help="Mandatory skills with evidence")
    b.metric("Missing or unverified", len(out["missing_mandatory"]))
    c.metric("Preferred not confirmed", len(out["preferred_missing"]))

    skills, quals, why, raw = st.tabs(["Skills", "Experience and qualification",
                                       "Score breakdown", "JSON"])
    with skills:
        left, right = st.columns(2)
        with left:
            st.subheader("Matched skills")
            for m in out["matched_skills"]:
                # words found in the resume is weaker than skill evidence, so show it in amber
                status = "words_found" if m["evidence"] == "words_found_only" else "met"
                card(m["requirement"], status,
                     f'{m["type"].title()} · evidence: {m["evidence"].replace("_", " ")}')
            if not out["matched_skills"]:
                st.info("No requirement is backed by evidence.")
        with right:
            st.subheader("Missing mandatory requirements")
            st.caption("Unknown = cannot be confirmed. Not met = confirmed gap.")
            for m in out["missing_mandatory"]:
                card(m["requirement"], m["status"], m["reason"])
            if not out["missing_mandatory"]:
                st.success("Nothing mandatory is missing.")
        if out["preferred_missing"]:
            with st.expander("Preferred skills not confirmed"):
                for m in out["preferred_missing"]:
                    card(m["requirement"], m["status"], m["reason"])
    with quals:
        for title, key in (("Experience", "experience_assessment"),
                           ("Qualification", "education_assessment")):
            card(title, out[key]["status"], out[key]["note"])
    with why:
        parts = out["score_breakdown"]
        if parts is None:
            st.info("No breakdown: this score comes from the word-matching safety rule.")
        else:
            st.caption("Points the linear model gave each feature (weight × value).")
            for name, pts in parts["model_points"].items():
                width = max(0, min(100, pts / 30 * 100))
                html(f'<div class="row"><span>{escape(FEATURE_LABELS.get(name, name))}</span>'
                     f'<b>{pts:+g}</b></div><div class="track">'
                     f'<div class="fill" style="width:{width}%"></div></div>')
            st.write(f"Model score **{parts['model_score']}** → after rubric rules "
                     f"**{parts['score_after_rules']}**")
    with raw:
        st.download_button("Download JSON", json.dumps(out, indent=2), "prediction.json")
        st.json(out)
    st.caption(out["score_meaning"])


st.set_page_config(page_title="Candidate-Job Match", page_icon="🎯", layout="wide")
html(CSS)
html('<div class="hero"><h1>🎯 Candidate-Job Match</h1><p>See how well a resume fits a role, '
     'what is proven, what is missing and why.</p></div>')
if not model_available():
    st.error("No trained model found. Run the training commands in the README first.")
    st.stop()

left, right = st.columns(2, gap="large")
with left:
    st.subheader("📄 Resume")
    upload = st.file_uploader("Upload a PDF", type=["pdf"])
    pdf_text = ""
    if upload is not None:
        pdf_text, error = extract_pdf_text(upload)
        if error:
            st.warning(error)
        else:
            st.success("PDF read. It is used instead of the text box.")
            with st.expander("Check the extracted text"):
                st.text(pdf_text)
    typed = st.text_area("Or paste resume text", height=230, key="resume_text")
with right:
    st.subheader("💼 Job description")
    jd = st.text_area("Paste the job description", height=360, key="jd_text")

go, sample = st.columns([3, 1])
clicked = go.button("Evaluate match", type="primary", use_container_width=True)
sample.button("Load example", on_click=load_sample, use_container_width=True)

inputs = (pdf_text or typed, jd)
if clicked:
    with st.spinner("Reading and scoring..."):
        st.session_state.result = (inputs, predict(*inputs))
saved = st.session_state.get("result")
if saved and saved[0] == inputs:      # hide old results once the inputs change
    st.divider()
    show_result(saved[1])
