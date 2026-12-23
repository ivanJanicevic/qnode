"""Local dashboard: `uv run expense-ui`.

Serves one page on 127.0.0.1 that shows the results joined with claims.csv, with the original PDF next to
each decision. The page can also start a pipeline run and follow it live: the run happens in a background
thread here, and the page polls /api/status. Standard library only.

A run from the dashboard writes to its own file (default results.ui.csv), so it never overwrites the
committed results.csv.
"""

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
import webbrowser
from collections import Counter
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

from .cli import DEFAULT_MODEL
from .llm import FatalApiError, GeminiExtractor
from .pipeline import load_claims, run, write_results
from .rules import load_policy

PAGE = Path(__file__).with_name("ui.html")
STEPS = ["load", "extract", "dedupe", "decide", "write"]
# Browsers cannot send a custom header cross-origin without a CORS preflight, which this server never
# approves. Requiring it on POST stops another website from starting a run (and spending API quota).
RUN_HEADER = "X-Expense-UI"

log = logging.getLogger(__name__)


def load_rows(claims_path: Path, results_path: Path) -> list[dict]:
    if not results_path.is_file():
        return []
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


@dataclass(frozen=True)
class Config:
    claims: Path
    documents: Path
    policy: Path
    results: Path
    run_output: Path
    model: str
    rpm: float
    max_attempts: int
    api_key: str | None


class RunManager:
    """Runs the pipeline in a background thread (one run at a time) and keeps a live, JSON-ready state."""

    def __init__(self, config: Config):
        self.config = config
        self.lock = threading.Lock()
        self.results_path = config.results
        self.state = self._new_state("idle")

    @staticmethod
    def _new_state(status: str) -> dict[str, Any]:
        return {
            "status": status,  # idle | running | done | error
            "started": None,
            "finished": None,
            "steps": {step: {"state": "idle", "detail": ""} for step in STEPS},
            "total": 0,
            "extracted": 0,
            "cached": 0,
            "failed": 0,
            "claims": {},  # claim id -> {"stage": pending|extracting|extracted|failed|decided, "decision": ...}
            "decisions": {},
            "log": [],
            "error": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def start(self, use_cache: bool) -> bool:
        with self.lock:
            if self.state["status"] == "running":
                return False
            self.state = self._new_state("running")
            self.state["started"] = time.time()
        threading.Thread(target=self._run, args=(use_cache,), daemon=True).start()
        return True

    # --- the run itself (background thread) ---

    def _run(self, use_cache: bool) -> None:
        config = self.config
        package_logger = logging.getLogger("expense_pipeline")
        handler = _StateLogHandler(self)
        package_logger.addHandler(handler)
        package_logger.setLevel(logging.INFO)
        try:
            self._step("load", "active")
            policy = load_policy(config.policy)
            claims = load_claims(config.claims)
            with self.lock:
                self.state["total"] = len(claims)
                self.state["claims"] = {str(claim.id): {"stage": "pending"} for claim in claims}
            self._step("load", "done", f"{len(claims)} claims · policy loaded")

            extractor = GeminiExtractor(
                api_key=config.api_key or "",
                model=config.model,
                policy_text=policy.text,
                rpm=config.rpm,
                max_attempts=config.max_attempts,
                cache_dir=Path(".cache/extractions") if use_cache else None,
            )
            self._step("extract", "active", f"{config.model} · ≤ {config.rpm:g} requests/min")
            results = run(claims, config.documents, extractor, policy, on_event=self._on_event)

            counts = Counter(result.decision for result in results)
            with self.lock:
                self.state["decisions"] = dict(counts)
            self._step("decide", "done", " · ".join(f"{v} {k.replace('_', ' ').lower()}" for k, v in counts.items()))

            self._step("write", "active")
            write_results(results, config.run_output)
            self.results_path = config.run_output
            self._step("write", "done", config.run_output.name)
            log.info("Run finished: results written to %s", config.run_output)
            self._finish("done")
        except FatalApiError as exc:
            log.error("Stopped: %s", exc)
            self._finish("error", str(exc))
        except Exception as exc:  # report anything unexpected on the page instead of losing it in a thread
            log.exception("Run failed")
            self._finish("error", f"{type(exc).__name__}: {exc}")
        finally:
            package_logger.removeHandler(handler)

    def _on_event(self, name: str, **data: Any) -> None:
        with self.lock:
            state = self.state
            claim = state["claims"].get(str(data.get("claim_id")))
            if name == "claim_started" and claim is not None:
                claim["stage"] = "extracting"
                state["steps"]["extract"]["detail"] = f"claim {data['index']} of {data['total']}"
            elif name == "claim_extracted" and claim is not None:
                claim["stage"] = "extracted" if data["ok"] else "failed"
                state["extracted" if data["ok"] else "failed"] += 1
                state["cached"] += 1 if data["cached"] else 0
            elif name == "duplicates_found":
                state["steps"]["extract"] = {
                    "state": "done",
                    "detail": f"{state['extracted']} read · {state['cached']} from cache · {state['failed']} failed",
                }
                shared = len(data["duplicates"])
                state["steps"]["dedupe"] = {
                    "state": "done",
                    "detail": f"{shared} claims share a document" if shared else "no duplicates",
                }
                state["steps"]["decide"] = {"state": "active", "detail": "applying policy rules"}
            elif name == "claim_decided" and claim is not None:
                claim["stage"] = "decided"
                claim["decision"] = data["decision"]

    def _step(self, step: str, step_state: str, detail: str = "") -> None:
        with self.lock:
            self.state["steps"][step] = {"state": step_state, "detail": detail}

    def _finish(self, status: str, error: str | None = None) -> None:
        with self.lock:
            self.state["status"] = status
            self.state["error"] = error
            self.state["finished"] = time.time()
            if error:
                for step in self.state["steps"].values():
                    if step["state"] == "active":
                        step["state"] = "error"

    def add_log(self, level: str, message: str) -> None:
        with self.lock:
            self.state["log"].append({"time": time.strftime("%H:%M:%S"), "level": level, "message": message})
            del self.state["log"][:-300]


class _StateLogHandler(logging.Handler):
    """Copies the pipeline's log lines (progress, retries, errors) into the live state for the page."""

    def __init__(self, manager: RunManager):
        super().__init__(level=logging.INFO)
        self.manager = manager

    def emit(self, record: logging.LogRecord) -> None:
        self.manager.add_log(record.levelname, record.getMessage().strip())


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, manager: RunManager, **kwargs):
        self.manager = manager
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        config = self.manager.config
        if path == "/":
            return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/status":
            return self.send_json({
                **self.manager.snapshot(),
                "api_key": bool(config.api_key),
                "model": config.model,
                "rpm": config.rpm,
                "results_file": self.manager.results_path.name,
            })
        if path == "/api/results":
            return self.send_json(load_rows(config.claims, self.manager.results_path))
        if path.startswith("/documents/"):
            file = document_path(config.documents, path.removeprefix("/documents/"))
            if file:
                return self.send(file.read_bytes(), "application/pdf")
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.headers.get(RUN_HEADER) != "1":
            return self.send_json({"error": "missing header"}, HTTPStatus.FORBIDDEN)
        if not self.manager.config.api_key:
            return self.send_json({"error": "GEMINI_API_KEY is not set (see .env.example)"}, HTTPStatus.BAD_REQUEST)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        if not self.manager.start(use_cache=bool(body.get("use_cache", True))):
            return self.send_json({"error": "a run is already in progress"}, HTTPStatus.CONFLICT)
        self.send_json({"started": True}, HTTPStatus.ACCEPTED)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send(json.dumps(payload).encode(), "application/json", status)

    def send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args) -> None:  # keep the terminal quiet
        pass


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Open the local dashboard: review results and run the pipeline live.")
    parser.add_argument("--results", type=Path, default=Path("results.csv"), help="results shown on start")
    parser.add_argument("--run-output", type=Path, default=Path("results.ui.csv"), help="where a dashboard run writes")
    parser.add_argument("--claims", type=Path, default=Path("data/claims.csv"))
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    parser.add_argument("--policy", type=Path, default=Path("policy.toml"))
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--rpm", type=float, default=12)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = parser.parse_args()

    if args.run_output.resolve() == args.results.resolve():
        print("--run-output must differ from --results, so a dashboard run cannot overwrite it.", file=sys.stderr)
        return 2

    config = Config(
        claims=args.claims,
        documents=args.documents.resolve(),
        policy=args.policy,
        results=args.results,
        run_output=args.run_output,
        model=args.model,
        rpm=args.rpm,
        max_attempts=args.max_attempts,
        api_key=os.getenv("GEMINI_API_KEY"),
    )
    handler = partial(Handler, manager=RunManager(config))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        print(f"Cannot listen on port {args.port} ({exc.strerror}). Try another one: --port 8800", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{args.port}/"
    print(f"Expense dashboard: {url}  (Ctrl+C to stop)")
    if not config.api_key:
        print("GEMINI_API_KEY is not set: reviewing works, the Run button is disabled.")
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
