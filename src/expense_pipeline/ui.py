"""Local review dashboard: `uv run expense-ui`.

Serves one read-only page on 127.0.0.1 that shows results.csv joined with claims.csv, with the original
PDF next to each decision. Standard library only; nothing is written.
"""

import argparse
import csv
import json
import sys
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .pipeline import load_claims

PAGE = Path(__file__).with_name("ui.html")


def load_rows(claims_path: Path, results_path: Path) -> list[dict]:
    with results_path.open(encoding="utf-8", newline="") as file:
        results = {int(row["id"]): row for row in csv.DictReader(file)}
    rows = []
    for claim in load_claims(claims_path):
        result = results.get(claim.id)
        if result is None:
            continue
        rows.append({
            "id": claim.id,
            "employee": claim.employee,
            "submitted": claim.submitted_date,
            "claimed": float(claim.amount_eur),
            "description": claim.description,
            "document": claim.document,
            "category": result["category"],
            "amount": float(result["amount_eur"]),
            "decision": result["decision"],
            "reasoning": result["reasoning"],
        })
    return rows


def document_path(documents: Path, name: str) -> Path | None:
    """The PDF to serve for a requested name, or None. Only a bare *.pdf file name inside `documents` is allowed,
    so a request cannot read anything else (e.g. `../.env`)."""
    if name != Path(name).name or not name.lower().endswith(".pdf"):
        return None
    file = documents / name
    return file if file.is_file() else None


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, page: bytes, documents: Path, **kwargs):
        self.page, self.documents = page, documents
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/":
            return self.send(self.page, "text/html; charset=utf-8")
        if path.startswith("/documents/"):
            file = document_path(self.documents, path.removeprefix("/documents/"))
            if file:
                return self.send(file.read_bytes(), "application/pdf")
        self.send_error(HTTPStatus.NOT_FOUND)

    def send(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args) -> None:  # keep the terminal quiet
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Open a local dashboard for results.csv.")
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--claims", type=Path, default=Path("data/claims.csv"))
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = parser.parse_args()

    if not args.results.is_file():
        print(f"{args.results} not found. Run `uv run expense-pipeline` first.", file=sys.stderr)
        return 2

    data = json.dumps(load_rows(args.claims, args.results)).replace("</", "<\\/")
    page = PAGE.read_text(encoding="utf-8").replace("/*__DATA__*/[]", data).encode()
    handler = partial(Handler, page=page, documents=args.documents.resolve())
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        print(f"Cannot listen on port {args.port} ({exc.strerror}). Try another one: --port 8800", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{args.port}/"
    print(f"Expense review dashboard: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
