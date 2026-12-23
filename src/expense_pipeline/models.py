"""Data types shared by the pipeline stages."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, get_args

from pydantic import BaseModel, Field

Category = Literal["meal", "transport", "accommodation", "equipment", "software", "services", "other"]
Decision = Literal["APPROVED", "REJECTED", "MANUAL_REVIEW"]
CATEGORIES: tuple[str, ...] = get_args(Category)


@dataclass(frozen=True)
class Claim:
    id: int
    employee: str
    submitted_date: str
    amount_eur: Decimal
    description: str
    document: str


# --- What the AI model returns for one document (also used as Gemini's response schema). ---
# No default values: the Gemini response schema does not support them.


class LineItem(BaseModel):
    description: str = Field(description="Item text exactly as on the document, joined into one line.")
    amount: float = Field(description="Line total (quantity x price). Negative on a credit note.")
    category: Category = Field(description="Expense category of this single line item.")
    is_alcohol: bool = Field(description="True if the item is an alcoholic drink (beer, wine, spirits, brandy...).")
    is_personal: bool = Field(
        description="True if the item is for private use, not work (games, toys, groceries for home, ...)."
    )


class Extraction(BaseModel):
    document_type: Literal["receipt", "invoice", "ticket", "credit_note", "other"]
    vendor: str = Field(description="Name of the business that issued the document.")
    document_number: str | None = Field(description="Receipt / invoice / ticket number as printed, or null.")
    document_date: str | None = Field(description="Issue date as YYYY-MM-DD, or null.")
    currency: str = Field(description="ISO currency code of the total, e.g. EUR.")
    total_amount: float = Field(description="Document total as printed. Negative on a credit note.")
    line_items: list[LineItem]
    nights: int | None = Field(description="Number of hotel nights billed, or null if no overnight stay.")
    transport_kind: Literal["public_transport", "taxi", "none"] = Field(
        description="public_transport for bus/train/tram/metro/airport bus/transport pass; taxi for taxi or "
        "ride-hailing; none otherwise."
    )
    is_client_meal: bool = Field(description="True if the claim says the meal was with a client.")
    client_name: str | None = Field(description="Client name given in the claim description, or null.")
    business_purpose: Literal["clear", "unclear", "personal"] = Field(
        description="clear: claim description and document together show a plausible work reason. "
        "unclear: the description is vague (e.g. 'misc'), the items are generic, or the circumstances are "
        "doubtful (e.g. taxi in the middle of the night on a weekend for a 'meeting'). "
        "personal: the document shows a private purchase or contradicts the description."
    )
    purpose_note: str = Field(
        description="One short sentence explaining the business_purpose judgement, citing what the document "
        "shows. Written for a human reviewer."
    )


@dataclass(frozen=True)
class Result:
    id: int
    category: Category
    amount_eur: Decimal
    decision: Decision
    reasoning: str
