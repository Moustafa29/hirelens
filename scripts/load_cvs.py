"""Upload every PDF in a folder to a running HireLens API.

Run from the project root, with the server running:
    python -m scripts.load_cvs eval/sample_cvs
    python -m scripts.load_cvs eval/sample_cvs --api https://your-name-hirelens.hf.space
The API key is read from --key, or from HIRELENS_API_KEY in the environment.
Already-stored PDFs are skipped by the API without any LLM call.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload CV PDFs to HireLens")
    parser.add_argument("folder", nargs="?", default="eval/sample_cvs")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base URL of the API")
    parser.add_argument("--key", default=os.getenv("HIRELENS_API_KEY"), help="API key, if the server needs one")
    args = parser.parse_args()

    pdfs = sorted(Path(args.folder).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {args.folder}")
    headers = {"X-API-Key": args.key} if args.key else {}
    # Generous timeout: a sleeping free-tier host wakes up first, then may try several models
    with httpx.Client(base_url=args.api.rstrip("/"), headers=headers, timeout=400) as client:
        for pdf in pdfs:
            try:
                response = client.post("/candidates", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
            except httpx.TimeoutException:
                print(f"{pdf.name}: timed out; run the script again (stored CVs are skipped)")
                continue
            if response.status_code == 401:
                sys.exit("The server needs an API key: pass --key or set HIRELENS_API_KEY.")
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
