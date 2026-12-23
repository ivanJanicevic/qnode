"""Command-line entry point: `uv run expense-pipeline`."""

import argparse
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from .llm import FatalApiError, GeminiExtractor
from .pipeline import load_claims, run, write_results
from .rules import load_policy

# A named model version rather than the "-latest" alias: the alias is not enabled for every API key, and a
# fixed version keeps results reproducible. Override with --model or GEMINI_MODEL.
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Process expense claims with an AI model and the expense policy.")
    parser.add_argument("--claims", type=Path, default=Path("data/claims.csv"))
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    parser.add_argument("--policy", type=Path, default=Path("policy.toml"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--rpm", type=float, default=12, help="max requests per minute (free tier allows ~15)")
    parser.add_argument("--max-attempts", type=int, default=6, help="attempts per document on temporary errors")
    parser.add_argument("--no-cache", action="store_true", help="ignore cached model answers in .cache/")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("google_genai", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set. Put it in .env (see .env.example) or export it.", file=sys.stderr)
        return 2

    policy = load_policy(args.policy)
    claims = load_claims(args.claims)
    extractor = GeminiExtractor(
        api_key=api_key,
        model=args.model,
        policy_text=policy.text,
        rpm=args.rpm,
        max_attempts=args.max_attempts,
        cache_dir=None if args.no_cache else Path(".cache/extractions"),
    )
    logging.info("Processing %d claims with %s at <= %g requests/minute", len(claims), args.model, args.rpm)

    try:
        results = run(claims, args.documents, extractor, policy)
    except FatalApiError as exc:
        logging.error("Stopping: %s. Check GEMINI_API_KEY and the model name; no results were written.", exc)
        return 1
    write_results(results, args.output)

    counts = Counter(result.decision for result in results)
    logging.info("Wrote %s: %s", args.output, ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
