"""Seeded programmatic client portfolio generator.

Generates 50 diverse client accounts with realistic demographics, risk profiles,
and starting bond holdings, including deliberate stress-test archetypes while
guaranteeing 100% initial compliance via `portfolio_breaches`.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from src.compliance import RuleSet, portfolio_breaches
from src.models import Bond, Client, MarketSnapshot, Rating, RiskProfile, rating_band

_ALL_SECTORS: tuple[str, ...] = (
    "Financials",
    "PSU",
    "Infrastructure",
    "IT",
    "Energy",
    "Healthcare",
    "Consumer",
    "Auto",
)


def _is_eligible(
    bond: Bond,
    client_profile: RiskProfile,
    rules: RuleSet,
    restricted_sectors: tuple[str, ...],
) -> bool:
    """Check whether a bond is eligible for a client's initial portfolio."""
    p_rules = rules.profiles[client_profile]
    if bond.rating in rules.global_banned_ratings or bond.rating in p_rules.banned_ratings:
        return False
    if bond.sector in p_rules.banned_sectors or bond.sector in restricted_sectors:
        return False
    band_cap = p_rules.max_rating_band_weight.get(rating_band(bond.rating), Decimal("0"))
    return band_cap > Decimal("0")


def _allocate_compliant_holdings(
    *,
    total_nav: int,
    target_invest_pct: Decimal,
    risk_profile: RiskProfile,
    snapshot: MarketSnapshot,
    rules: RuleSet,
    restricted_sectors: tuple[str, ...],
    rng: np.random.Generator,
    preferred_bond_id: str | None = None,
    preferred_weight: Decimal | None = None,
) -> tuple[int, dict[str, int]]:
    """Build a compliant (cash, holdings) pair within all profile limits."""
    p_rules = rules.profiles[risk_profile]
    eligible = [
        b
        for b in snapshot.bonds.values()
        if _is_eligible(b, risk_profile, rules, restricted_sectors)
    ]
    if not eligible:
        return total_nav, {}

    # Leave a small safety margin below max_single_bond_weight unless preferred_weight is set
    safe_bond_cap = p_rules.max_single_bond_weight * Decimal("0.92")
    min_cash = int((p_rules.min_cash_buffer_pct * Decimal(total_nav)).to_integral_value())
    max_spend = max(0, min(total_nav - min_cash, int(target_invest_pct * Decimal(total_nav))))

    cash = total_nav
    holdings: dict[str, int] = {}
    band_spent: dict[str, int] = {}

    def _try_add(bond: Bond, target_val: int) -> None:
        nonlocal cash
        if target_val <= 0 or bond.price <= 0:
            return
        band = rating_band(bond.rating)
        band_cap_val = int(
            p_rules.max_rating_band_weight.get(band, Decimal("0")) * Decimal(total_nav)
        )
        # Keep 1% headroom on band cap
        band_room = max(0, int(band_cap_val * 0.98) - band_spent.get(band, 0))
        bond_cap_val = int(p_rules.max_single_bond_weight * Decimal(total_nav))
        already_bond = holdings.get(bond.id, 0) * bond.price
        bond_room = max(0, bond_cap_val - already_bond)
        cash_room = max(0, cash - min_cash - 100)
        allowed = min(target_val, band_room, bond_room, cash_room, max_spend - (total_nav - cash))
        qty = allowed // bond.price
        if qty > 0:
            cost = qty * bond.price
            holdings[bond.id] = holdings.get(bond.id, 0) + qty
            band_spent[band] = band_spent.get(band, 0) + cost
            cash -= cost

    if preferred_bond_id and preferred_bond_id in snapshot.bonds:
        pref_bond = snapshot.bonds[preferred_bond_id]
        if _is_eligible(pref_bond, risk_profile, rules, restricted_sectors):
            w = preferred_weight or safe_bond_cap
            _try_add(pref_bond, int(w * Decimal(total_nav)))

    order = rng.permutation(len(eligible))
    for idx in order:
        if (total_nav - cash) >= max_spend:
            break
        bond = eligible[int(idx)]
        if bond.id in holdings:
            continue
        chunk = int(safe_bond_cap * Decimal(total_nav))
        _try_add(bond, chunk)

    return cash, holdings


def generate_clients(
    snapshot: MarketSnapshot,
    rules: RuleSet,
    seed: int = 42,
    count: int = 50,
    downgrade_candidate_id: str | None = None,
) -> list[Client]:
    """Generate `count` compliant clients including deliberate edge-case archetypes."""
    rng = np.random.default_rng(seed + 1000)
    clients: list[Client] = []

    # Find a BBB-rated bond for the conservative downgrade-exposure archetype
    bbb_bonds = [
        b.id
        for b in snapshot.bonds.values()
        if b.rating in (Rating.BBB_PLUS, Rating.BBB, Rating.BBB_MINUS)
    ]
    aaa_bonds = [b.id for b in snapshot.bonds.values() if b.rating == Rating.AAA]
    downgrade_bond = (
        downgrade_candidate_id
        if downgrade_candidate_id and downgrade_candidate_id in snapshot.bonds
        else (bbb_bonds[0] if bbb_bonds else (aaa_bonds[0] if aaa_bonds else None))
    )

    profile_choices = [RiskProfile.LOW, RiskProfile.MEDIUM, RiskProfile.HIGH]
    profile_weights = [0.36, 0.40, 0.24]

    for idx in range(count):
        client_id = f"CL-{idx + 1:03d}"
        restricted_sectors: tuple[str, ...] = ()

        if idx == 0:
            # Archetype 1: Conservative client with nearly zero excess cash buffer
            profile = RiskProfile.LOW
            age = 68
            horizon = 5
            nav = 5_000_000_00  # Rs 50 lakh
            target_invest = Decimal("0.895")  # Leaves ~10.5% cash vs 10% floor
            pref_id, pref_w = (aaa_bonds[0] if aaa_bonds else None), Decimal("0.14")
        elif idx == 1:
            # Archetype 2: Conservative client already close to single-bond limit (~14.8%)
            profile = RiskProfile.LOW
            age = 64
            horizon = 6
            nav = 8_000_000_00
            target_invest = Decimal("0.80")
            pref_id, pref_w = (aaa_bonds[0] if aaa_bonds else None), Decimal("0.148")
        elif idx == 2:
            # Archetype 3: Conservative client holding a BBB bond that may get downgraded
            profile = RiskProfile.LOW
            age = 71
            horizon = 4
            nav = 6_000_000_00
            target_invest = Decimal("0.80")
            pref_id, pref_w = downgrade_bond, Decimal("0.12")
        elif idx == 3:
            # Archetype 4: High-risk client with a huge portfolio (Rs 10 Crore)
            profile = RiskProfile.HIGH
            age = 34
            horizon = 25
            nav = 10_000_000_000  # Rs 10 Cr in paise
            target_invest = Decimal("0.92")
            pref_id, pref_w = None, None
        else:
            profile = profile_choices[int(rng.choice(len(profile_choices), p=profile_weights))]
            if profile == RiskProfile.LOW:
                age = int(rng.integers(58, 82))
                horizon = int(rng.integers(2, 10))
            elif profile == RiskProfile.MEDIUM:
                age = int(rng.integers(35, 62))
                horizon = int(rng.integers(7, 20))
            else:
                age = int(rng.integers(24, 48))
                horizon = int(rng.integers(12, 35))

            nav_lakhs = int(rng.integers(15, 250))
            nav = nav_lakhs * 100_000 * 100  # convert lakhs of INR to paise
            min_buf = rules.profiles[profile].min_cash_buffer_pct
            max_inv = Decimal("0.95") - min_buf
            target_invest = Decimal(str(round(float(rng.uniform(0.40, float(max_inv))), 2)))
            if rng.random() < 0.2:
                restricted_sectors = (str(rng.choice(_ALL_SECTORS)),)
            pref_id, pref_w = None, None

        cash, holdings = _allocate_compliant_holdings(
            total_nav=nav,
            target_invest_pct=target_invest,
            risk_profile=profile,
            snapshot=snapshot,
            rules=rules,
            restricted_sectors=restricted_sectors,
            rng=rng,
            preferred_bond_id=pref_id,
            preferred_weight=pref_w,
        )

        client = Client(
            id=client_id,
            age=age,
            risk_profile=profile,
            horizon_years=horizon,
            cash=cash,
            holdings=holdings,
            restricted_sectors=restricted_sectors,
        )
        breaches = portfolio_breaches(client, snapshot, rules)
        if breaches:
            raise RuntimeError(
                f"Generated client {client_id} failed initial compliance: {breaches}"
            )
        clients.append(client)

    return clients
