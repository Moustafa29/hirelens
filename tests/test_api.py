import json

from fastapi.testclient import TestClient
from fpdf import FPDF

from app.llm import ProviderUnavailableError
from app.main import app, get_completer
from tests.test_cv_parser import VALID


def make_pdf(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())


def client_with(output: str) -> TestClient:
    app.dependency_overrides[get_completer] = lambda: (lambda messages, schema: output)
    return TestClient(app)


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_parse_cv_pdf():
    client = client_with(json.dumps(VALID))
    pdf = make_pdf("Moustafa Ahmed - Junior AI Engineer at Globant")
    response = client.post("/cv/parse", files={"file": ("cv.pdf", pdf, "application/pdf")})
    assert response.status_code == 200
    assert response.json()["full_name"] == "Moustafa Ahmed"


def test_rejects_non_pdf():
    client = client_with(json.dumps(VALID))
    response = client.post("/cv/parse", files={"file": ("cv.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_busy_provider_returns_503():
    def busy(messages, schema):
        raise ProviderUnavailableError("all models busy")

    app.dependency_overrides[get_completer] = lambda: busy
    response = TestClient(app).post(
        "/cv/parse", files={"file": ("cv.pdf", make_pdf("Some CV text"), "application/pdf")}
    )
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"


def test_empty_pdf_returns_422():
    client = client_with(json.dumps(VALID))
    response = client.post("/cv/parse", files={"file": ("cv.pdf", make_pdf(""), "application/pdf")})
    assert response.status_code == 422
