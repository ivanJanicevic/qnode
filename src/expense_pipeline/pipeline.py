"""Pipeline: load claims and documents, extract facts with the AI model, apply the policy, write results."""

import csv
import hashlib
import logging
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Protocol

from .llm import FatalApiError
from .models import Claim, Extraction, Result
from .rules import Policy, decide, failed, money

log = logging.getLogger(__name__)

RESULT_COLUMNS = ["id", "category", "amount_eur", "decision", "reasoning"]


class Extractor(Protocol):
    def extract(self, claim: Claim, pdf: bytes) -> Extraction: ...


# Optional progress hook, e.g. for the dashboard: called as on_event("claim_decided", claim_id=3, ...).
EventHandler = Callable[..., Any]


def no_events(name: str, **data: Any) -> None:
    pass


def load_claims(path: Path) -> list[Claim]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            Claim(
                id=int(row["id"]),
                employee=row["employee"].strip(),
                submitted_date=row["submitted_date"].strip(),
                amount_eur=money(Decimal(row["amount_eur"])),
                description=row["description"].strip(),
                document=row["document"].strip(),
            )
            for row in csv.DictReader(file)
        ]


def run(
    claims: list[Claim],
    documents_dir: Path,
    extractor: Extractor,
    policy: Policy,
    on_event: EventHandler = no_events,
) -> list[Result]:
    extractions: dict[int, Extraction] = {}
    file_hashes: dict[int, str] = {}
    results: dict[int, Result] = {}

    for index, claim in enumerate(claims, start=1):
        log.info("[%d/%d] claim %d: %s", index, len(claims), claim.id, claim.document)
        on_event("claim_started", claim_id=claim.id, index=index, total=len(claims))
        # Only the file name is used, so a value in the CSV cannot point outside the documents folder.
        path = documents_dir / Path(claim.document).name
        if not path.is_file():
            results[claim.id] = failed(claim, f"document {claim.document} not found")
            on_event("claim_extracted", claim_id=claim.id, ok=False, cached=False)
            continue
        pdf = path.read_bytes()
        file_hashes[claim.id] = hashlib.sha256(pdf).hexdigest()
        try:
            extractions[claim.id] = extractor.extract(claim, pdf)
            on_event("claim_extracted", claim_id=claim.id, ok=True, cached=getattr(extractor, "last_from_cache", False))
        except FatalApiError:
            raise
        except Exception as exc:  # one bad document must not stop the whole run
            log.error("  extraction failed: %s", exc)
            results[claim.id] = failed(claim, str(exc))
            on_event("claim_extracted", claim_id=claim.id, ok=False, cached=False)

    duplicates = find_duplicates(extractions, file_hashes)
    on_event("duplicates_found", duplicates=duplicates)
    for claim in claims:
        if claim.id in extractions:
            results[claim.id] = decide(claim, extractions[claim.id], duplicates.get(claim.id, []), policy)
    for claim in claims:
        on_event("claim_decided", claim_id=claim.id, decision=results[claim.id].decision)
    return [results[claim.id] for claim in claims]


def find_duplicates(extractions: dict[int, Extraction], file_hashes: dict[int, str]) -> dict[int, list[int]]:
    """Claims whose documents are the same, by file content or by issuer + number + date + total.

    The second check matters: the same receipt can be submitted twice as two different PDF files.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    for claim_id, file_hash in file_hashes.items():
        groups[("file", file_hash)].append(claim_id)
    for claim_id, extraction in extractions.items():
        if extraction.document_number:
            groups[(
                "document",
                normalize(extraction.vendor),
                normalize(extraction.document_number),
                extraction.document_date,
                money(extraction.total_amount),
            )].append(claim_id)

    duplicates: dict[int, set[int]] = defaultdict(set)
    for claim_ids in groups.values():
        for claim_id in claim_ids:
            duplicates[claim_id].update(other for other in claim_ids if other != claim_id)
    return {claim_id: sorted(others) for claim_id, others in duplicates.items() if others}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def write_results(results: list[Result], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RESULT_COLUMNS)
        for result in results:
            writer.writerow([result.id, result.category, f"{result.amount_eur:.2f}", result.decision, result.reasoning])
