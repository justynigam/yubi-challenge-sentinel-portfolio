"""Hypothesis property-based tests proving Compliance Gate invariants."""

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from src.compliance import check, compute_nav, load_rules, portfolio_breaches
from src.models import (
    ApprovedOrder,
    Bond,
    Client,
    MarketSnapshot,
    Proposal,
    Rating,
    RiskProfile,
    Side,
)

_RULES = load_rules("config/rules.yaml")

_RATINGS = st.sampled_from(list(Rating))
_SECTORS = st.sampled_from(["Financials", "PSU", "IT", "Energy", "Crypto"])
_PROFILES = st.sampled_from(list(RiskProfile))
_SIDES = st.sampled_from(list(Side))


@st.composite
def _market_and_client(draw: st.DrawFn) -> tuple[MarketSnapshot, Client, str, Side, int]:
    """Generate a random market snapshot, a compliant client, and a random proposal."""
    num_bonds = draw(st.integers(min_value=3, max_value=8))
    bonds: dict[str, Bond] = {}
    for i in range(num_bonds):
        bid = f"B-{i}"
        bonds[bid] = Bond(
            id=bid,
            issuer=f"Issuer-{i}",
            sector=draw(_SECTORS),
            rating=draw(_RATINGS),
            coupon=Decimal("0.075"),
            maturity=Decimal("5.0"),
            price=draw(st.integers(min_value=1_000, max_value=250_000)),
            is_liquid=draw(st.booleans()),
        )

    snapshot = MarketSnapshot(day=1, base_rate=Decimal("0.065"), bonds=bonds)
    profile = draw(_PROFILES)
    cash = draw(st.integers(min_value=1_000_000, max_value=50_000_000))
    client = Client(
        id="CL-HYP",
        age=draw(st.integers(min_value=20, max_value=80)),
        risk_profile=profile,
        horizon_years=draw(st.integers(min_value=1, max_value=30)),
        cash=cash,
        holdings={},
    )
    target_bid = draw(st.sampled_from(list(bonds.keys())))
    side = draw(_SIDES)
    qty = draw(st.integers(min_value=1, max_value=500))
    return snapshot, client, target_bid, side, qty


@settings(max_examples=500, deadline=None)
@given(data=_market_and_client())
def test_approved_buy_never_leaves_portfolio_in_breach(
    data: tuple[MarketSnapshot, Client, str, Side, int],
) -> None:
    """Invariant: any ApprovedOrder from a compliant start keeps post-trade breaches == 0."""
    snapshot, client, target_bid, side, qty = data
    assert portfolio_breaches(client, snapshot, _RULES) == []

    proposal = Proposal(
        client_id=client.id,
        bond_id=target_bid,
        side=side,
        quantity=qty,
    )
    outcome = check(client, proposal, snapshot, _RULES)
    if isinstance(outcome, ApprovedOrder):
        bond = snapshot.bonds[outcome.bond_id]
        post_holdings = dict(client.holdings)
        if outcome.side == Side.BUY:
            post_cash = client.cash - outcome.quantity * bond.price
            new_qty = post_holdings.get(outcome.bond_id, 0) + outcome.quantity
            post_holdings[outcome.bond_id] = new_qty
        else:
            post_cash = client.cash + outcome.quantity * bond.price
            rem = post_holdings.get(outcome.bond_id, 0) - outcome.quantity
            if rem <= 0:
                post_holdings.pop(outcome.bond_id, None)
            else:
                post_holdings[outcome.bond_id] = rem

        post_client = client.model_copy(update={"cash": post_cash, "holdings": post_holdings})
        assert post_client.cash >= 0
        assert compute_nav(post_client, snapshot) == compute_nav(client, snapshot)
        assert portfolio_breaches(post_client, snapshot, _RULES) == []
