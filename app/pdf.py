"""Text extraction from PDF CVs. Scanned (image-only) PDFs get an OCR fallback in a later step."""

import io

from pypdf import PdfReader


class EmptyPDFError(Exception):
    """The PDF has no extractable text, which usually means it is a scanned image."""


def extract_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if not text:
        raise EmptyPDFError("No text found in PDF (it may be scanned; OCR support comes later).")
    return text
