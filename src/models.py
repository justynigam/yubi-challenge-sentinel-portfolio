"""Core domain models for the Autonomous Portfolio Management System.

All monetary amounts (cash, bond prices, trade values) are represented as
integer paise (1 INR = 100 paise) to prevent floating-point rounding drift.
Any rate-to-paise conversion uses round-half-even (banker's rounding).
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Rating(str, Enum):
    """Standard credit ratings ordered from highest quality (AAA) to default (D)."""

    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB_PLUS = "BB+"
    BB = "BB"
    BB_MINUS = "BB-"
    B_PLUS = "B+"
    B = "B"
    B_MINUS = "B-"
    CCC = "CCC"
    CC = "CC"
    C = "C"
    D = "D"


RATING_ORDER: tuple[Rating, ...] = tuple(Rating)
RATING_RANK: dict[Rating, int] = {r: idx for idx, r in enumerate(RATING_ORDER)}


def rating_band(rating: Rating) -> str:
    """Group granular ratings into broad compliance bands (AAA, AA, A, BBB, HY, D)."""
    if rating == Rating.AAA:
        return "AAA"
    if rating in (Rating.AA_PLUS, Rating.AA, Rating.AA_MINUS):
        return "AA"
    if rating in (Rating.A_PLUS, Rating.A, Rating.A_MINUS):
        return "A"
    if rating in (Rating.BBB_PLUS, Rating.BBB, Rating.BBB_MINUS):
        return "BBB"
    if rating == Rating.D:
        return "D"
    return "HY"


class RiskProfile(str, Enum):
    """Client risk tolerance classification."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Side(str, Enum):
    """Trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class ReasonCode(str, Enum):
    """Deterministic compliance rejection and breach reason codes."""

    CONCENTRATION_LIMIT = "CONCENTRATION_LIMIT"
    RATING_BAND_LIMIT = "RATING_BAND_LIMIT"
    CASH_BUFFER = "CASH_BUFFER"
    TURNOVER_LIMIT = "TURNOVER_LIMIT"
    MAX_TRADE_SIZE = "MAX_TRADE_SIZE"
    UNSUITABLE_FOR_PROFILE = "UNSUITABLE_FOR_PROFILE"
    BANNED_SECTOR = "BANNED_SECTOR"
    BANNED_RATING = "BANNED_RATING"
    CLIENT_RESTRICTION = "CLIENT_RESTRICTION"
    INSUFFICIENT_CASH = "INSUFFICIENT_CASH"
    INSUFFICIENT_HOLDINGS = "INSUFFICIENT_HOLDINGS"
    UNKNOWN_BOND = "UNKNOWN_BOND"
    ILLIQUID_BOND = "ILLIQUID_BOND"
    DUPLICATE_PROPOSAL = "DUPLICATE_PROPOSAL"


class Bond(BaseModel):
    """Immutable fixed-income instrument snapshot."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    rating: Rating
    coupon: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    maturity: Decimal = Field(gt=Decimal("0"))
    price: int = Field(gt=0, description="Clean price in integer paise")
    is_liquid: bool = True


class Client(BaseModel):
    """Immutable client account state with cash and holdings in exact units."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    age: int = Field(ge=18, le=120)
    risk_profile: RiskProfile
    horizon_years: int = Field(ge=1, le=60)
    cash: int = Field(ge=0, description="Available cash in integer paise")
    holdings: dict[str, int] = Field(default_factory=dict)
    restricted_sectors: tuple[str, ...] = ()
    restricted_bonds: tuple[str, ...] = ()
    max_single_bond_weight: Decimal | None = Field(
        default=None, gt=Decimal("0"), le=Decimal("1")
    )

    @field_validator("holdings")
    @classmethod
    def validate_holdings(cls, value: dict[str, int]) -> dict[str, int]:
        """Ensure all holding keys are non-empty and quantities are non-negative."""
        cleaned: dict[str, int] = {}
        for bond_id, qty in value.items():
            if not bond_id:
                raise ValueError("Bond ID in holdings must be non-empty")
            if qty < 0:
                raise ValueError(f"Holding quantity for {bond_id} cannot be negative: {qty}")
            if qty > 0:
                cleaned[bond_id] = qty
        return cleaned


class Proposal(BaseModel):
    """Unverified trade proposal emitted by an agent. Cannot be executed directly."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    client_id: str = Field(min_length=1)
    bond_id: str = Field(min_length=1)
    side: Side
    quantity: int = Field(gt=0)
    rationale: str = ""
    is_corrective: bool = False


# Private sentinel token: only the compliance gate may mint ApprovedOrder instances.
_GATE_TOKEN = object()


class ApprovedOrder(BaseModel):
    """Compliance-approved order.

    Construction outside the compliance module is blocked at runtime by
    requiring the private `_GATE_TOKEN` sentinel.
    """

    model_config = ConfigDict(frozen=True)

    proposal_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    bond_id: str = Field(min_length=1)
    side: Side
    quantity: int = Field(gt=0)
    rationale: str = ""
    is_corrective: bool = False
    approved_at_day: int = Field(ge=0)
    rule_version: int = Field(ge=1)
    trade_value: int = Field(gt=0, description="Trade notional in integer paise")
    post_trade_nav: int = Field(ge=0, description="Estimated post-trade NAV in integer paise")

    def __init__(self, /, _gate_token: object | None = None, **data: Any) -> None:
        if _gate_token is not _GATE_TOKEN:
            raise PermissionError(
                "ApprovedOrder cannot be constructed outside the compliance gate"
            )
        super().__init__(**data)

    @classmethod
    def model_validate(cls, *args: Any, **kwargs: Any) -> ApprovedOrder:
        """Block direct model_validate outside the compliance gate."""
        raise PermissionError(
            "ApprovedOrder cannot be validated/constructed outside the compliance gate"
        )

    @classmethod
    def model_construct(cls, *args: Any, **kwargs: Any) -> ApprovedOrder:
        """Block direct model_construct outside the compliance gate."""
        raise PermissionError(
            "ApprovedOrder cannot be constructed outside the compliance gate"
        )

    @model_validator(mode="before")
    @classmethod
    def _reject_direct_validation(cls, data: Any) -> Any:
        return data


def _mint_approved_order(
    *,
    proposal: Proposal,
    approved_at_day: int,
    rule_version: int,
    trade_value: int,
    post_trade_nav: int,
) -> ApprovedOrder:
    """Internal factory reserved for `src.compliance` to mint ApprovedOrder."""
    return ApprovedOrder(
        _gate_token=_GATE_TOKEN,
        proposal_id=proposal.id,
        client_id=proposal.client_id,
        bond_id=proposal.bond_id,
        side=proposal.side,
        quantity=proposal.quantity,
        rationale=proposal.rationale,
        is_corrective=proposal.is_corrective,
        approved_at_day=approved_at_day,
        rule_version=rule_version,
        trade_value=trade_value,
        post_trade_nav=post_trade_nav,
    )


class Rejection(BaseModel):
    """Compliance rejection containing the original proposal and reason codes."""

    model_config = ConfigDict(frozen=True)

    proposal: Proposal
    reason_codes: tuple[ReasonCode, ...] = Field(min_length=1)
    details: str = ""
    rejected_at_day: int = Field(default=0, ge=0)


class MarketSnapshot(BaseModel):
    """Point-in-time market state for a single trading day."""

    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=0)
    base_rate: Decimal = Field(ge=Decimal("0"))
    bonds: dict[str, Bond]
