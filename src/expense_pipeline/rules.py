"""Deterministic policy engine.

The AI model only reports facts about a document (see models.Extraction). Every decision is made
here, in plain code, so it is predictable, testable and cannot be talked into approving something
by text inside a PDF.
"""

import tomllib
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from .models import Category, Claim, Extraction, Result

CENT = Decimal("0.01")


@dataclass(frozen=True)
class Policy:
    meal_eur: Decimal
    client_meal_eur: Decimal
    accommodation_per_night_eur: Decimal
    equipment_software_services_eur: Decimal
    amount_tolerance_eur: Decimal
    text: str


def load_policy(path: Path) -> Policy:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    limits = {key: Decimal(str(value)) for key, value in data["limits"].items()}
    return Policy(**limits, text=data["policy"]["text"].strip())


def money(value: float | Decimal) -> Decimal:
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def eur(value: Decimal) -> str:
    return f"{value:.2f} EUR"


def main_category(extraction: Extraction) -> Category:
    """The category with the largest total across line items (ties go to the first one listed)."""
    totals: dict[Category, Decimal] = defaultdict(Decimal)
    for item in extraction.line_items:
        totals[item.category] += abs(money(item.amount))
    return max(totals, key=totals.__getitem__) if totals else "other"


def failed(claim: Claim, error: str) -> Result:
    return Result(
        id=claim.id,
        category="other",
        amount_eur=claim.amount_eur,
        decision="MANUAL_REVIEW",
        reasoning=f"The document could not be processed automatically ({error}). Reviewer should check "
        f"{claim.document} by hand against the claimed {eur(claim.amount_eur)}.",
    )


def decide(claim: Claim, extraction: Extraction, duplicate_of: list[int], policy: Policy) -> Result:
    category = main_category(extraction)
    amount = money(extraction.total_amount)
    items = extraction.line_items

    def result(decision, reasoning: str) -> Result:
        return Result(claim.id, category, amount, decision, reasoning)

    # Rules 10 and 9 always route to a person, whatever else the document contains.
    if extraction.document_type == "credit_note" or amount < 0 or claim.amount_eur < 0:
        return result(
            "MANUAL_REVIEW",
            f"Credit note of {eur(amount)} from {extraction.vendor}: a refund, not an expense. Reviewer should "
            "check whether the original purchase was reimbursed and offset the refund against it.",
        )
    if duplicate_of:
        others = ", ".join(f"#{other}" for other in duplicate_of)
        number = f" no. {extraction.document_number}" if extraction.document_number else ""
        return result(
            "MANUAL_REVIEW",
            f"The same document ({extraction.vendor}{number}, {eur(amount)}) is also submitted in claim {others}. "
            "Reviewer should check whether it was already reimbursed and approve at most one of these claims.",
        )

    rejections: list[str] = []
    reviews: list[str] = []

    alcohol = [item for item in items if item.is_alcohol]
    if alcohol:
        names = ", ".join(item.description for item in alcohol)
        rejections.append(f"The document contains alcohol ({names}), which is not reimbursed.")

    personal = [item for item in items if item.is_personal]
    if personal or extraction.business_purpose == "personal":
        rejections.append(f"Personal expenses are not reimbursed: {extraction.purpose_note}")

    # Checks on hard facts come before the model's judgement of the purpose, so they are reported first.
    items_total = sum((money(item.amount) for item in items), Decimal(0))
    if extraction.currency.upper() != "EUR":
        reviews.append(
            f"The document is in {extraction.currency}, not EUR. Reviewer should convert the amount and check it."
        )
    elif abs(claim.amount_eur - amount) > policy.amount_tolerance_eur:
        reviews.append(
            f"The claim is for {eur(claim.amount_eur)} but the document shows {eur(amount)}. "
            "Reviewer should check which amount is correct with the employee."
        )
    if items and abs(items_total - amount) > policy.amount_tolerance_eur:
        # Guards against a misread document: the extracted line items must add up to the extracted total.
        reviews.append(
            f"The line items read from the document add up to {eur(items_total)}, not the total {eur(amount)}. "
            "Reviewer should check the document amounts."
        )
    if extraction.business_purpose == "unclear":
        reviews.append(
            f"The business purpose is unclear: {extraction.purpose_note} "
            "Reviewer should ask the employee what the expense was for."
        )

    approval = f"{category.capitalize()} expense of {eur(amount)} has a clear business purpose and meets the policy."

    if category == "meal":
        if extraction.is_client_meal and extraction.client_name:
            limit, label = policy.client_meal_eur, f"a client meal ({extraction.client_name})"
        else:
            limit, label = policy.meal_eur, "a regular meal"
        if extraction.is_client_meal and not extraction.client_name and amount > policy.meal_eur:
            reviews.append(
                f"Client meal of {eur(amount)} without the client's name. "
                "Reviewer should ask for the client's name (client meal limit is "
                f"{eur(policy.client_meal_eur)})."
            )
        elif amount > limit:
            rejections.append(f"Meal of {eur(amount)} is over the {eur(limit)} limit for {label}.")
        approval = f"Meal of {eur(amount)} is within the {eur(limit)} limit for {label}, with no alcohol."

    elif category == "accommodation":
        room = sum((money(i.amount) for i in items if i.category == "accommodation"), Decimal(0))
        if not extraction.nights:
            reviews.append(
                f"Accommodation of {eur(room)} without a clear number of nights. "
                "Reviewer should check the nightly rate against the "
                f"{eur(policy.accommodation_per_night_eur)} limit."
            )
        else:
            rate = money(room / extraction.nights)
            nights = f"{extraction.nights} night{'s' if extraction.nights > 1 else ''}"
            if rate > policy.accommodation_per_night_eur:
                rejections.append(
                    f"Room rate of {eur(rate)} per night ({nights}) is over the "
                    f"{eur(policy.accommodation_per_night_eur)} per night limit."
                )
            approval = (
                f"Room rate of {eur(rate)} per night ({nights}) is within the "
                f"{eur(policy.accommodation_per_night_eur)} limit."
            )
            if room != amount:
                approval += f" The other items on the bill ({eur(amount - room)}) are normal trip costs."

    elif category == "transport":
        if extraction.transport_kind == "taxi":
            approval = f"Taxi ride of {eur(amount)} for business: {extraction.purpose_note}"
        else:
            approval = f"Public transport ticket of {eur(amount)}; public transport is always reimbursed."

    elif category in ("equipment", "software", "services"):
        limit = policy.equipment_software_services_eur
        if amount > limit:
            reviews.append(
                f"{category.capitalize()} purchase of {eur(amount)} is over the {eur(limit)} approval limit. "
                "Reviewer should confirm the purchase was needed for work and agreed in advance."
            )
        else:
            approval = (
                f"{category.capitalize()} expense of {eur(amount)} is within the {eur(limit)} limit and has a "
                "clear business purpose."
            )

    # A policy violation outweighs an open question; the first (most important) finding is reported.
    if rejections:
        return result("REJECTED", rejections[0])
    if reviews:
        return result("MANUAL_REVIEW", reviews[0])
    return result("APPROVED", approval)
