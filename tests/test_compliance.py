"""Boundary and rule-coverage tests for Phase 2 Compliance Gate."""

from decimal import Decimal

from src.compliance import (
    ProfileRules,
    RuleSet,
    check,
    load_rules,
    portfolio_breaches,
)
from src.models import (
    ApprovedOrder,
    Bond,
    Client,
    MarketSnapshot,
    Proposal,
    Rating,
    ReasonCode,
    Rejection,
    RiskProfile,
    Side,
)


def _bond(
    bond_id: str,
    *,
    rating: Rating = Rating.AAA,
    sector: str = "Financials",
    price: int = 100_000,
    is_liquid: bool = True,
) -> Bond:
    return Bond(
        id=bond_id,
        issuer=f"Issuer-{bond_id}",
        sector=sector,
        rating=rating,
        coupon=Decimal("0.07"),
        maturity=Decimal("5.0"),
        price=price,
        is_liquid=is_liquid,
    )


def _rules_for_boundary() -> RuleSet:
    """Controlled RuleSet with clean integer boundaries on a 10,000,000 paise NAV."""
    low = ProfileRules(
        max_single_bond_weight=Decimal("0.15"),
        min_cash_buffer_pct=Decimal("0.10"),
        max_single_trade_pct=Decimal("0.20"),
        max_daily_turnover_pct=Decimal("0.30"),
        banned_sectors=("Crypto",),
        banned_ratings=(Rating.BB, Rating.D),
        max_rating_band_weight={
            "AAA": Decimal("1.00"),
            "AA": Decimal("0.80"),
            "A": Decimal("0.40"),
            "BBB": Decimal("0.20"),
            "HY": Decimal("0.00"),
            "D": Decimal("0.00"),
        },
    )
    return RuleSet(
        version=1,
        global_banned_ratings=(Rating.D,),
        profiles={
            RiskProfile.LOW: low,
            RiskProfile.MEDIUM: low,
            RiskProfile.HIGH: low,
        },
    )


def _snapshot(bonds: list[Bond], day: int = 1) -> MarketSnapshot:
    return MarketSnapshot(
        day=day,
        base_rate=Decimal("0.065"),
        bonds={b.id: b for b in bonds},
    )


def test_load_runtime_yaml_rules() -> None:
    rules = load_rules("config/rules.yaml")
    assert rules.version == 1
    assert RiskProfile.LOW in rules.profiles
    assert RiskProfile.MEDIUM in rules.profiles
    assert RiskProfile.HIGH in rules.profiles


def test_concentration_limit_exact_boundary() -> None:
    # NAV = 10,000,000 paise. Max single bond = 15% = 1,500,000 paise.
    # Bond price = 100,000 paise -> limit is exactly 15 units.
    # Test 15 units (at limit), 14 units (limit - 1), 16 units (limit + 1).
    rules = _rules_for_boundary()
    b_aaa = _bond("B-AAA", rating=Rating.AAA, price=100_000)
    snap = _snapshot([b_aaa])
    client = Client(
        id="C1",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=10_000_000,
    )

    for qty in (14, 15):
        res = check(
            client,
            Proposal(client_id="C1", bond_id="B-AAA", side=Side.BUY, quantity=qty),
            snap,
            rules,
        )
        assert isinstance(res, ApprovedOrder)

    rej = check(
        client,
        Proposal(client_id="C1", bond_id="B-AAA", side=Side.BUY, quantity=16),
        snap,
        rules,
    )
    assert isinstance(rej, Rejection)
    assert ReasonCode.CONCENTRATION_LIMIT in rej.reason_codes


def test_rating_band_limit_exact_boundary() -> None:
    # NAV = 10,000,000. BBB band cap = 20% = 2,000,000 (20 units at 100,000).
    # Client already holds 10 units of B-BBB1 (1,000,000) and buys B-BBB2.
    # Buying 10 units -> band = 2,000,000 (at limit, APPROVED).
    # Buying 11 units -> band = 2,100,000 (limit + 1, REJECTED).
    rules = _rules_for_boundary()
    b1 = _bond("B-BBB1", rating=Rating.BBB, price=100_000)
    b2 = _bond("B-BBB2", rating=Rating.BBB_MINUS, price=100_000)
    snap = _snapshot([b1, b2])
    client = Client(
        id="C1",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=9_000_000,
        holdings={"B-BBB1": 10},
    )

    for qty in (9, 10):
        res = check(
            client,
            Proposal(client_id="C1", bond_id="B-BBB2", side=Side.BUY, quantity=qty),
            snap,
            rules,
        )
        assert isinstance(res, ApprovedOrder)

    rej = check(
        client,
        Proposal(client_id="C1", bond_id="B-BBB2", side=Side.BUY, quantity=11),
        snap,
        rules,
    )
    assert isinstance(rej, Rejection)
    assert ReasonCode.RATING_BAND_LIMIT in rej.reason_codes


def test_cash_buffer_exact_boundary() -> None:
    # NAV = 1,000,000. Min cash buffer = 10% = 100,000.
    # Bond price = 10,000. Client holds 80 units of B1 (800,000) + 200,000 cash.
    # Buying 10 units of B2 (100,000) leaves 100,000 cash (at limit, APPROVED).
    # Buying 11 units of B2 (110,000) leaves 90,000 cash (below limit, REJECTED).
    rules = _rules_for_boundary()
    b1 = _bond("B1", rating=Rating.AAA, price=10_000)
    b2 = _bond("B2", rating=Rating.AAA, price=10_000)
    snap = _snapshot([b1, b2])
    client = Client(
        id="C1",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=200_000,
        holdings={"B1": 80},
    )
    # Override single bond limit via client? No, 10 units * 10,000 = 100,000 = 10% < 15%.
    # Wait: B1 is 80% > 15%, that's fine for testing B2's cash buffer check.
    for qty in (9, 10):
        res = check(
            client,
            Proposal(client_id="C1", bond_id="B2", side=Side.BUY, quantity=qty),
            snap,
            rules,
        )
        assert isinstance(res, ApprovedOrder)

    rej = check(
        client,
        Proposal(client_id="C1", bond_id="B2", side=Side.BUY, quantity=11),
        snap,
        rules,
    )
    assert isinstance(rej, Rejection)
    assert ReasonCode.CASH_BUFFER in rej.reason_codes


def test_max_trade_size_and_daily_turnover_exact_boundaries() -> None:
    # NAV = 10,000,000. max_single_trade_pct = 20% (2,000,000 = 20 units).
    # max_daily_turnover_pct = 30% (3,000,000 = 30 units).
    # Raise concentration limit to 1.00 in a custom ruleset to isolate trade/turnover.
    base = _rules_for_boundary()
    low = base.profiles[RiskProfile.LOW].model_copy(
        update={"max_single_bond_weight": Decimal("1.00")}
    )
    rules = base.model_copy(update={"profiles": {RiskProfile.LOW: low}})

    b1 = _bond("B1", rating=Rating.AAA, price=100_000)
    snap = _snapshot([b1])
    client = Client(
        id="C1",
        age=40,
        risk_profile=RiskProfile.LOW,
        horizon_years=10,
        cash=10_000_000,
    )

    # Single trade size boundary: 19, 20 pass; 21 fails MAX_TRADE_SIZE
    assert isinstance(
        check(
            client,
            Proposal(client_id="C1", bond_id="B1", side=Side.BUY, quantity=20),
            snap,
            rules,
        ),
        ApprovedOrder,
    )
    rej_size = check(
        client, Proposal(client_id="C1", bond_id="B1", side=Side.BUY, quantity=21), snap, rules
    )
    assert isinstance(rej_size, Rejection)
    assert ReasonCode.MAX_TRADE_SIZE in rej_size.reason_codes

    # Turnover boundary: daily_turnover_so_far = 1,500,000 -> remaining = 1,500,000 (15 units).
    # 14, 15 pass; 16 fails TURNOVER_LIMIT
    assert isinstance(
        check(
            client,
            Proposal(client_id="C1", bond_id="B1", side=Side.BUY, quantity=15),
            snap,
            rules,
            daily_turnover_so_far=1_500_000,
        ),
        ApprovedOrder,
    )
    rej_turn = check(
        client,
        Proposal(client_id="C1", bond_id="B1", side=Side.BUY, quantity=16),
        snap,
        rules,
        daily_turnover_so_far=1_500_000,
    )
    assert isinstance(rej_turn, Rejection)
    assert ReasonCode.TURNOVER_LIMIT in rej_turn.reason_codes


def test_suitability_banned_sector_banned_rating_and_client_restriction() -> None:
    rules = _rules_for_boundary()
    b_hy = _bond("B-HY", rating=Rating.BB, price=100_000)
    b_def = _bond("B-DEF", rating=Rating.D, price=100_000)
    b_crypto = _bond("B-CRY", rating=Rating.AAA, sector="Crypto", price=100_000)
    b_rest = _bond("B-REST", rating=Rating.AAA, sector="Energy", price=100_000)
    snap = _snapshot([b_hy, b_def, b_crypto, b_rest])

    client = Client(
        id="C1",
        age=70,
        risk_profile=RiskProfile.LOW,
        horizon_years=3,
        cash=10_000_000,
        restricted_sectors=("Energy",),
    )

    p_hy = Proposal(client_id="C1", bond_id="B-HY", side=Side.BUY, quantity=1)
    r_hy = check(client, p_hy, snap, rules)
    assert isinstance(r_hy, Rejection) and ReasonCode.UNSUITABLE_FOR_PROFILE in r_hy.reason_codes

    p_def = Proposal(client_id="C1", bond_id="B-DEF", side=Side.BUY, quantity=1)
    r_def = check(client, p_def, snap, rules)
    assert isinstance(r_def, Rejection) and ReasonCode.BANNED_RATING in r_def.reason_codes

    p_cry = Proposal(client_id="C1", bond_id="B-CRY", side=Side.BUY, quantity=1)
    r_cry = check(client, p_cry, snap, rules)
    assert isinstance(r_cry, Rejection) and ReasonCode.BANNED_SECTOR in r_cry.reason_codes

    p_res = Proposal(client_id="C1", bond_id="B-REST", side=Side.BUY, quantity=1)
    r_res = check(client, p_res, snap, rules)
    assert isinstance(r_res, Rejection) and ReasonCode.CLIENT_RESTRICTION in r_res.reason_codes


def test_portfolio_breaches_detects_market_drift_and_downgrade() -> None:
    rules = _rules_for_boundary()
    b_downgraded = _bond("B1", rating=Rating.BB, price=100_000)
    b_aaa = _bond("B2", rating=Rating.AAA, price=100_000)
    snap = _snapshot([b_downgraded, b_aaa])

    client = Client(
        id="C1",
        age=70,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=1_000_000,
        holdings={"B1": 20, "B2": 70},  # B1 is 20% (>15%) and downgraded to BB
    )
    breaches = portfolio_breaches(client, snap, rules)
    codes = {b.reason_code for b in breaches}
    assert ReasonCode.UNSUITABLE_FOR_PROFILE in codes
    assert ReasonCode.CONCENTRATION_LIMIT in codes
    assert ReasonCode.RATING_BAND_LIMIT in codes
