"""Regression check: compare a results.csv with hand-labelled expected decisions.

    uv run expense-eval [--results results.csv] [--expected eval/expected.csv]

Exits with code 1 if any decision differs, a claim is missing, or a row breaks the output format,
so it can run in CI after a change to the prompt, the model or the rules.
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import get_args

from .models import CATEGORIES, Decision

DECISIONS = get_args(Decision)


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def format_errors(row: dict[str, str]) -> list[str]:
    problems = []
    if row["category"] not in CATEGORIES:
        problems.append(f"unknown category {row['category']!r}")
    if row["decision"] not in DECISIONS:
        problems.append(f"unknown decision {row['decision']!r}")
    if not re.fullmatch(r"-?\d+\.\d{2}", row["amount_eur"]):
        problems.append(f"amount {row['amount_eur']!r} is not rounded to two decimals")
    if not row["reasoning"].strip():
        problems.append("empty reasoning")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare results.csv with the expected decisions.")
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--expected", type=Path, default=Path("eval/expected.csv"))
    args = parser.parse_args()

    results, expected = read_rows(args.results), read_rows(args.expected)
    decision_hits = category_hits = 0
    failures: list[str] = []

    for claim_id, want in expected.items():
        got = results.get(claim_id)
        if got is None:
            failures.append(f"#{claim_id}: missing from {args.results}")
            continue
        failures += [f"#{claim_id}: {problem}" for problem in format_errors(got)]
        if got["decision"] == want["decision"]:
            decision_hits += 1
        else:
            failures.append(
                f"#{claim_id}: decision {got['decision']}, expected {want['decision']} ({want['note']})\n"
                f"      reasoning: {got['reasoning']}"
            )
        if got["category"] == want["category"]:
            category_hits += 1
        else:
            # Reported, but not a failure: category labels are a softer judgement than decisions.
            print(f"note #{claim_id}: category {got['category']}, expected {want['category']}")

    total = len(expected)
    print(f"decisions:  {decision_hits}/{total} match")
    print(f"categories: {category_hits}/{total} match")
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
