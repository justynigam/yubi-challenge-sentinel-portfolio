"""Unit tests for Phase 1 domain models and immutability/gate invariants."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.models import (
    ApprovedOrder,
    Bond,
    Client,
    Proposal,
    Rating,
    ReasonCode,
    Rejection,
    RiskProfile,
    Side,
    _mint_approved_order,
    rating_band,
)


def _sample_bond(**overrides) -> Bond:
    defaults = {
        "id": "BOND-001",
        "issuer": "HDFC Ltd",
        "sector": "Financials",
        "rating": Rating.AAA,
        "coupon": Decimal("0.075"),
        "maturity": Decimal("5.0"),
        "price": 100_000,  # Rs 1000.00 in paise
    }
    defaults.update(overrides)
    return Bond(**defaults)


def _sample_client(**overrides) -> Client:
    defaults = {
        "id": "CL-001",
        "age": 45,
        "risk_profile": RiskProfile.MEDIUM,
        "horizon_years": 10,
        "cash": 5_000_000,
        "holdings": {"BOND-001": 10},
    }
    defaults.update(overrides)
    return Client(**defaults)


def _sample_proposal(**overrides) -> Proposal:
    defaults = {
        "client_id": "CL-001",
        "bond_id": "BOND-001",
        "side": Side.BUY,
        "quantity": 5,
        "rationale": "Rebalance toward target duration",
    }
    defaults.update(overrides)
    return Proposal(**defaults)


def test_valid_models_construct_and_are_frozen() -> None:
    bond = _sample_bond()
    client = _sample_client()
    proposal = _sample_proposal()

    with pytest.raises(ValidationError):
        bond.price = 200_000  # type: ignore[misc]
    with pytest.raises(ValidationError):
        client.cash = 0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        proposal.quantity = 99  # type: ignore[misc]


@pytest.mark.parametrize("bad_rating", ["AAAA", "XYZ", "", "bbb"])
def test_unknown_rating_rejected(bad_rating: str) -> None:
    with pytest.raises(ValidationError):
        _sample_bond(rating=bad_rating)


@pytest.mark.parametrize("bad_price", [0, -1, -100_000])
def test_non_positive_bond_price_rejected(bad_price: int) -> None:
    with pytest.raises(ValidationError):
        _sample_bond(price=bad_price)


@pytest.mark.parametrize("bad_qty", [0, -1, -50])
def test_non_positive_proposal_quantity_rejected(bad_qty: int) -> None:
    with pytest.raises(ValidationError):
        _sample_proposal(quantity=bad_qty)


def test_negative_client_cash_or_holdings_rejected() -> None:
    with pytest.raises(ValidationError):
        _sample_client(cash=-1)
    with pytest.raises(ValidationError):
        _sample_client(holdings={"BOND-001": -3})


def test_unknown_risk_profile_or_side_rejected() -> None:
    with pytest.raises(ValidationError):
        _sample_client(risk_profile="ULTRA_RISKY")
    with pytest.raises(ValidationError):
        _sample_proposal(side="SHORT")


def test_approved_order_cannot_be_constructed_directly() -> None:
    payload = {
        "proposal_id": "p1",
        "client_id": "CL-001",
        "bond_id": "BOND-001",
        "side": Side.BUY,
        "quantity": 5,
        "rationale": "bypass attempt",
        "approved_at_day": 1,
        "rule_version": 1,
        "trade_value": 500_000,
        "post_trade_nav": 10_000_000,
    }
    with pytest.raises(PermissionError):
        ApprovedOrder(**payload)
    with pytest.raises(PermissionError):
        ApprovedOrder.model_validate(payload)
    with pytest.raises(PermissionError):
        ApprovedOrder.model_construct(**payload)


def test_gate_factory_mints_approved_order() -> None:
    proposal = _sample_proposal()
    order = _mint_approved_order(
        proposal=proposal,
        approved_at_day=3,
        rule_version=1,
        trade_value=500_000,
        post_trade_nav=6_000_000,
    )
    assert isinstance(order, ApprovedOrder)
    assert order.proposal_id == proposal.id
    assert order.trade_value == 500_000


def test_rejection_requires_at_least_one_reason() -> None:
    proposal = _sample_proposal()
    with pytest.raises(ValidationError):
        Rejection(proposal=proposal, reason_codes=())
    rej = Rejection(
        proposal=proposal,
        reason_codes=(ReasonCode.CONCENTRATION_LIMIT,),
        details="Exceeds 15% single-bond cap",
    )
    assert rej.reason_codes == (ReasonCode.CONCENTRATION_LIMIT,)


def test_rating_band_grouping() -> None:
    assert rating_band(Rating.AAA) == "AAA"
    assert rating_band(Rating.AA_MINUS) == "AA"
    assert rating_band(Rating.BBB_PLUS) == "BBB"
    assert rating_band(Rating.BB) == "HY"
    assert rating_band(Rating.D) == "D"
