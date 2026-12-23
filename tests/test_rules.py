from decimal import Decimal
from pathlib import Path

import pytest

from expense_pipeline.models import Claim, Extraction, LineItem
from expense_pipeline.pipeline import find_duplicates, run
from expense_pipeline.rules import decide, load_policy, main_category

POLICY = load_policy(Path(__file__).parent.parent / "policy.toml")


def item(description="Item", amount=10.0, category="meal", alcohol=False, personal=False) -> LineItem:
    return LineItem(
        description=description, amount=amount, category=category, is_alcohol=alcohol, is_personal=personal
    )


def extraction(items, **overrides) -> Extraction:
    fields = dict(
        document_type="receipt",
        vendor="Vendor",
        document_number="1/2026",
        document_date="2026-12-01",
        currency="EUR",
        total_amount=sum(i.amount for i in items),
        line_items=items,
        nights=None,
        transport_kind="none",
        is_client_meal=False,
        client_name=None,
        business_purpose="clear",
        purpose_note="Work related.",
    )
    return Extraction(**(fields | overrides))


def claim(amount, description="Work expense", claim_id=1, document="doc.pdf") -> Claim:
    return Claim(claim_id, "Ana", "2026-12-01", Decimal(str(amount)), description, document)


def decision(amount, items, duplicate_of=(), **overrides) -> str:
    return decide(claim(amount), extraction(items, **overrides), list(duplicate_of), POLICY).decision


def test_category_is_the_one_with_largest_total():
    items = [item(amount=20, category="meal"), item(amount=110, category="accommodation"), item(amount=10)]
    assert main_category(extraction(items)) == "accommodation"


@pytest.mark.parametrize(
    ("amount", "client", "name", "expected"),
    [
        (30, False, None, "APPROVED"),
        (30.01, False, None, "REJECTED"),
        (80, True, "Omega Ltd", "APPROVED"),
        (95, True, "Delta Ltd", "REJECTED"),
        (60, True, None, "MANUAL_REVIEW"),  # client meal over 30 EUR without the client's name
    ],
)
def test_meal_limits(amount, client, name, expected):
    assert decision(amount, [item(amount=amount)], is_client_meal=client, client_name=name) == expected


def test_alcohol_is_rejected_even_within_the_limit():
    items = [item("Draft beer", 12, alcohol=True), item("Plum brandy", 10, alcohol=True)]
    assert decision(22, items, is_client_meal=True, client_name="Beta Ltd") == "REJECTED"


def test_accommodation_limit_is_per_night_room_rate_not_bill_total():
    items = [item("Room", 110, "accommodation"), item("Dinner", 20, "meal"), item("Parking", 10, "transport")]
    assert decision(140, items, nights=1) == "APPROVED"
    assert decision(300, [item("Room", 150, "accommodation"), item("Room", 150, "accommodation")], nights=2) == "REJECTED"
    assert decision(110, [item("Room", 110, "accommodation")], nights=None) == "MANUAL_REVIEW"


@pytest.mark.parametrize("category", ["equipment", "software", "services"])
def test_200_eur_is_approved_and_above_goes_to_review(category):
    assert decision(200, [item(amount=200, category=category)]) == "APPROVED"
    assert decision(200.01, [item(amount=200.01, category=category)]) == "MANUAL_REVIEW"


def test_taxi_depends_on_business_purpose():
    taxi = [item("Ride", 14, "transport")]
    assert decision(14, taxi, transport_kind="taxi") == "APPROVED"
    assert decision(12, taxi, transport_kind="taxi", business_purpose="unclear") == "MANUAL_REVIEW"


def test_personal_items_are_rejected():
    items = [item("Game controller", 60, "equipment", personal=True), item("Video game", 30, "other", personal=True)]
    assert decision(90, items, business_purpose="personal") == "REJECTED"


def test_amount_must_match_document():
    result = decide(claim(30), extraction([item(amount=10, category="transport")]), [], POLICY)
    assert result.decision == "MANUAL_REVIEW"
    assert result.amount_eur == Decimal("10.00")
    assert "30.00 EUR" in result.reasoning and "10.00 EUR" in result.reasoning


def test_credit_note_and_duplicate_go_to_review():
    refund = [item("Refund", -20, "equipment")]
    assert decision(-20, refund, document_type="credit_note") == "MANUAL_REVIEW"
    assert decision(40, [item(amount=40, category="services")], duplicate_of=[25]) == "MANUAL_REVIEW"


def test_duplicates_are_found_by_content_even_with_different_files():
    same = extraction([item(amount=40)], vendor="Print Studio Plus", document_number="32782/2026")
    other = extraction([item(amount=40)], vendor="Print Studio Plus", document_number="99999/2026")
    found = find_duplicates({1: same, 2: same.model_copy(), 3: other}, {1: "a", 2: "b", 3: "c"})
    assert found == {1: [2], 2: [1]}


def test_failed_or_missing_documents_do_not_stop_the_run(tmp_path):
    (tmp_path / "ok.pdf").write_bytes(b"%PDF ok")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF broken")

    class FakeExtractor:
        def extract(self, claim, pdf):
            if pdf == b"%PDF broken":
                raise RuntimeError("model unavailable")
            return extraction([item(amount=25)])

    claims = [claim(25, claim_id=1, document="ok.pdf"), claim(30, claim_id=2, document="broken.pdf"),
              claim(5, claim_id=3, document="missing.pdf")]
    results = run(claims, tmp_path, FakeExtractor(), POLICY)
    assert [r.decision for r in results] == ["APPROVED", "MANUAL_REVIEW", "MANUAL_REVIEW"]
    assert "model unavailable" in results[1].reasoning


def test_line_items_must_add_up_to_the_total():
    misread = extraction([item(amount=10), item(amount=5)], total_amount=25)
    result = decide(claim(25), misread, [], POLICY)
    assert result.decision == "MANUAL_REVIEW"
    assert "add up to 15.00 EUR" in result.reasoning
