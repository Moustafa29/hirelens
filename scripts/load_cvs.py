"""Upload every PDF in a folder to a running HireLens API.

Run from the project root, with the server running:
    python -m scripts.load_cvs eval/sample_cvs
Already-stored PDFs are skipped by the API without any LLM call.
"""

import sys
import time
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000"


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/sample_cvs")
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {folder}")
    with httpx.Client(base_url=API, timeout=180) as client:
        for pdf in pdfs:
            response = client.post("/candidates", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
            if response.status_code != 200:
                print(f"{pdf.name}: {response.status_code} {response.json().get('detail')}")
                continue
            body = response.json()
            status = "added" if body["created"] else "already stored"
            print(f"{pdf.name}: {status} as #{body['id']} ({body['profile']['full_name']})")
            if body["created"]:
                time.sleep(2)  # stay under free-tier rate limits


if __name__ == "__main__":
    main()
