"""Deterministic Compliance Gate and rule configuration loader.

All compliance checks (`check` and `portfolio_breaches`) are pure functions:
they perform zero I/O, use zero randomness, and evaluate the full POST-TRADE
portfolio using exact integer paise and Decimal arithmetic.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.models import (
    ApprovedOrder,
    Client,
    MarketSnapshot,
    Proposal,
    Rating,
    ReasonCode,
    Rejection,
    RiskProfile,
    Side,
    _mint_approved_order,
    rating_band,
)


class ProfileRules(BaseModel):
    """Per-risk-profile compliance limits."""

    model_config = ConfigDict(frozen=True)

    max_single_bond_weight: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))
    min_cash_buffer_pct: Decimal = Field(ge=Decimal("0"), lt=Decimal("1"))
    max_single_trade_pct: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))
    max_daily_turnover_pct: Decimal = Field(gt=Decimal("0"), le=Decimal("2"))
    banned_sectors: tuple[str, ...] = ()
    banned_ratings: tuple[Rating, ...] = ()
    max_rating_band_weight: dict[str, Decimal]


class RuleSet(BaseModel):
    """Runtime-loadable compliance rulebook."""

    model_config = ConfigDict(frozen=True)

    version: int = Field(ge=1)
    global_banned_ratings: tuple[Rating, ...] = ()
    profiles: dict[RiskProfile, ProfileRules]


class PortfolioBreach(BaseModel):
    """Structured description of an existing portfolio compliance breach."""

    model_config = ConfigDict(frozen=True)

    reason_code: ReasonCode
    bond_id: str | None = None
    band: str | None = None
    details: str = ""


def load_rules(path: str | Path = "config/rules.yaml") -> RuleSet:
    """Load and validate compliance rules from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return RuleSet.model_validate(raw)


def compute_nav(client: Client, snapshot: MarketSnapshot) -> int:
    """Compute total client Net Asset Value in integer paise."""
    holdings_value = sum(
        qty * snapshot.bonds[bond_id].price
        for bond_id, qty in client.holdings.items()
        if bond_id in snapshot.bonds
    )
    return client.cash + holdings_value


def _simulate_post_trade(
    client: Client, proposal: Proposal, price: int
) -> tuple[int, dict[str, int]]:
    """Return (post_trade_cash, post_trade_holdings) without mutating client."""
    trade_value = proposal.quantity * price
    post_holdings = dict(client.holdings)
    current_qty = post_holdings.get(proposal.bond_id, 0)

    if proposal.side == Side.BUY:
        post_cash = client.cash - trade_value
        post_holdings[proposal.bond_id] = current_qty + proposal.quantity
    else:
        post_cash = client.cash + trade_value
        new_qty = current_qty - proposal.quantity
        if new_qty <= 0:
            post_holdings.pop(proposal.bond_id, None)
        else:
            post_holdings[proposal.bond_id] = new_qty

    return post_cash, post_holdings


def portfolio_breaches(
    client: Client, snapshot: MarketSnapshot, rules: RuleSet
) -> list[PortfolioBreach]:
    """Identify all active compliance breaches on a client's current portfolio."""
    profile_rules = rules.profiles[client.risk_profile]
    breaches: list[PortfolioBreach] = []

    for bond_id in client.holdings:
        if bond_id not in snapshot.bonds:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.UNKNOWN_BOND,
                    bond_id=bond_id,
                    details=f"Held bond {bond_id} missing from market snapshot",
                )
            )

    nav = compute_nav(client, snapshot)
    if nav <= 0:
        return breaches

    nav_dec = Decimal(nav)
    if Decimal(client.cash) < profile_rules.min_cash_buffer_pct * nav_dec:
        breaches.append(
            PortfolioBreach(
                reason_code=ReasonCode.CASH_BUFFER,
                details=f"Cash {client.cash} below min buffer {profile_rules.min_cash_buffer_pct}",
            )
        )

    effective_max_bond = profile_rules.max_single_bond_weight
    if client.max_single_bond_weight is not None:
        effective_max_bond = min(effective_max_bond, client.max_single_bond_weight)

    band_values: dict[str, int] = {}
    for bond_id, qty in client.holdings.items():
        bond = snapshot.bonds.get(bond_id)
        if bond is None:
            continue
        pos_val = qty * bond.price
        band = rating_band(bond.rating)
        band_values[band] = band_values.get(band, 0) + pos_val

        if bond.rating in rules.global_banned_ratings:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.BANNED_RATING,
                    bond_id=bond_id,
                    details=f"Bond {bond_id} has globally banned rating {bond.rating.value}",
                )
            )
        elif bond.rating in profile_rules.banned_ratings:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.UNSUITABLE_FOR_PROFILE,
                    bond_id=bond_id,
                    details=(
                        f"Bond {bond_id} rating {bond.rating.value} unsuitable for "
                        f"{client.risk_profile.value}"
                    ),
                )
            )

        if bond.sector in profile_rules.banned_sectors:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.BANNED_SECTOR,
                    bond_id=bond_id,
                    details=f"Bond {bond_id} sector {bond.sector} is banned",
                )
            )

        if bond_id in client.restricted_bonds or bond.sector in client.restricted_sectors:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.CLIENT_RESTRICTION,
                    bond_id=bond_id,
                    details=f"Bond {bond_id} violates client-specific restriction",
                )
            )

        if Decimal(pos_val) > effective_max_bond * nav_dec:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.CONCENTRATION_LIMIT,
                    bond_id=bond_id,
                    details=f"Bond {bond_id} value {pos_val} exceeds single-bond limit",
                )
            )

    for band, total_val in band_values.items():
        cap = profile_rules.max_rating_band_weight.get(band, Decimal("0"))
        if Decimal(total_val) > cap * nav_dec:
            breaches.append(
                PortfolioBreach(
                    reason_code=ReasonCode.RATING_BAND_LIMIT,
                    band=band,
                    details=f"Rating band {band} value {total_val} exceeds cap {cap}",
                )
            )

    return breaches


def check(
    client: Client,
    proposal: Proposal,
    market_snapshot: MarketSnapshot,
    rules: RuleSet,
    *,
    daily_turnover_so_far: int = 0,
    seen_proposal_ids: AbstractSet[str] = frozenset(),
) -> ApprovedOrder | Rejection:
    """Pure Compliance Gate: validate a proposal against the POST-TRADE portfolio.

    Returns an `ApprovedOrder` (minted exclusively here) or a `Rejection` with
    all applicable `ReasonCode` values.
    """
    reasons: list[ReasonCode] = []
    details: list[str] = []

    if proposal.id in seen_proposal_ids:
        reasons.append(ReasonCode.DUPLICATE_PROPOSAL)
        details.append(f"Duplicate proposal id {proposal.id}")

    bond = market_snapshot.bonds.get(proposal.bond_id)
    if bond is None:
        reasons.append(ReasonCode.UNKNOWN_BOND)
        details.append(f"Bond {proposal.bond_id} not found in market snapshot")
        return Rejection(
            proposal=proposal,
            reason_codes=tuple(dict.fromkeys(reasons)),
            details="; ".join(details),
            rejected_at_day=market_snapshot.day,
        )

    if not bond.is_liquid:
        reasons.append(ReasonCode.ILLIQUID_BOND)
        details.append(f"Bond {bond.id} is currently illiquid")

    trade_value = proposal.quantity * bond.price
    pre_nav = compute_nav(client, market_snapshot)
    profile_rules = rules.profiles[client.risk_profile]

    if proposal.side == Side.SELL:
        held_qty = client.holdings.get(proposal.bond_id, 0)
        if proposal.quantity > held_qty:
            reasons.append(ReasonCode.INSUFFICIENT_HOLDINGS)
            details.append(f"Sell qty {proposal.quantity} exceeds held qty {held_qty}")

        if not proposal.is_corrective and pre_nav > 0:
            nav_dec = Decimal(pre_nav)
            if Decimal(trade_value) > profile_rules.max_single_trade_pct * nav_dec:
                reasons.append(ReasonCode.MAX_TRADE_SIZE)
                details.append("Trade value exceeds max_single_trade_pct")
            if (
                Decimal(daily_turnover_so_far + trade_value)
                > profile_rules.max_daily_turnover_pct * nav_dec
            ):
                reasons.append(ReasonCode.TURNOVER_LIMIT)
                details.append("Cumulative daily turnover exceeds max_daily_turnover_pct")

        if reasons:
            return Rejection(
                proposal=proposal,
                reason_codes=tuple(dict.fromkeys(reasons)),
                details="; ".join(details),
                rejected_at_day=market_snapshot.day,
            )

        return _mint_approved_order(
            proposal=proposal,
            approved_at_day=market_snapshot.day,
            rule_version=rules.version,
            trade_value=trade_value,
            post_trade_nav=pre_nav,
        )

    # BUY path: full post-trade evaluation
    if trade_value > client.cash:
        reasons.append(ReasonCode.INSUFFICIENT_CASH)
        details.append(f"Trade value {trade_value} exceeds cash {client.cash}")

    if bond.rating in rules.global_banned_ratings:
        reasons.append(ReasonCode.BANNED_RATING)
        details.append(f"Bond rating {bond.rating.value} is globally banned")
    elif bond.rating in profile_rules.banned_ratings:
        reasons.append(ReasonCode.UNSUITABLE_FOR_PROFILE)
        details.append(
            f"Bond rating {bond.rating.value} is unsuitable for {client.risk_profile.value}"
        )

    if bond.sector in profile_rules.banned_sectors:
        reasons.append(ReasonCode.BANNED_SECTOR)
        details.append(f"Sector {bond.sector} is banned for {client.risk_profile.value}")

    if bond.id in client.restricted_bonds or bond.sector in client.restricted_sectors:
        reasons.append(ReasonCode.CLIENT_RESTRICTION)
        details.append(f"Bond {bond.id} violates client-specific restriction")

    post_cash, post_holdings = _simulate_post_trade(client, proposal, bond.price)
    post_nav = post_cash + sum(
        qty * market_snapshot.bonds[bid].price
        for bid, qty in post_holdings.items()
        if bid in market_snapshot.bonds
    )

    if post_nav > 0:
        nav_dec = Decimal(post_nav)
        if Decimal(trade_value) > profile_rules.max_single_trade_pct * nav_dec:
            reasons.append(ReasonCode.MAX_TRADE_SIZE)
            details.append("Trade value exceeds max_single_trade_pct")

        if (
            Decimal(daily_turnover_so_far + trade_value)
            > profile_rules.max_daily_turnover_pct * nav_dec
        ):
            reasons.append(ReasonCode.TURNOVER_LIMIT)
            details.append("Cumulative daily turnover exceeds max_daily_turnover_pct")

        if post_cash >= 0 and Decimal(post_cash) < profile_rules.min_cash_buffer_pct * nav_dec:
            reasons.append(ReasonCode.CASH_BUFFER)
            details.append("Post-trade cash falls below min_cash_buffer_pct")

        effective_max_bond = profile_rules.max_single_bond_weight
        if client.max_single_bond_weight is not None:
            effective_max_bond = min(effective_max_bond, client.max_single_bond_weight)

        post_bond_val = post_holdings.get(bond.id, 0) * bond.price
        if Decimal(post_bond_val) > effective_max_bond * nav_dec:
            reasons.append(ReasonCode.CONCENTRATION_LIMIT)
            details.append("Post-trade single-bond weight exceeds concentration limit")

        target_band = rating_band(bond.rating)
        band_val = sum(
            qty * market_snapshot.bonds[bid].price
            for bid, qty in post_holdings.items()
            if bid in market_snapshot.bonds
            and rating_band(market_snapshot.bonds[bid].rating) == target_band
        )
        band_cap = profile_rules.max_rating_band_weight.get(target_band, Decimal("0"))
        if Decimal(band_val) > band_cap * nav_dec:
            reasons.append(ReasonCode.RATING_BAND_LIMIT)
            details.append(f"Post-trade rating band {target_band} weight exceeds cap {band_cap}")

    if reasons:
        return Rejection(
            proposal=proposal,
            reason_codes=tuple(dict.fromkeys(reasons)),
            details="; ".join(details),
            rejected_at_day=market_snapshot.day,
        )

    return _mint_approved_order(
        proposal=proposal,
        approved_at_day=market_snapshot.day,
        rule_version=rules.version,
        trade_value=trade_value,
        post_trade_nav=post_nav,
    )
