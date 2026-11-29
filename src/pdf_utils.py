"""PDF -> text for the UI. Never raises: returns (text, error_message_or_None)."""
import pdfplumber


def extract_pdf_text(file):
    try:
        with pdfplumber.open(file) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages).strip()
    except Exception:
        return "", "This file could not be read as a PDF. Paste the resume text instead."
    if not text:
        return "", "No text found (probably a scanned image). Paste the resume text instead."
    return text, None
