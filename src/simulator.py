"""Seeded synthetic bond market simulator for 504 trading days.

Generates a diverse universe of bonds and simulates daily prices from:
  1. A mean-reverting risk-free rate component
  2. A rating-linked credit-spread component
  3. Idiosyncratic daily noise

Supports configurable shock events (rating downgrade, surprise default,
rate spike, liquidity squeeze) whose effects propagate to `MarketSnapshot`
on the exact day they occur.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal
from enum import Enum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.models import RATING_ORDER, RATING_RANK, Bond, MarketSnapshot, Rating

SECTORS: tuple[str, ...] = (
    "Financials",
    "PSU",
    "Infrastructure",
    "IT",
    "Energy",
    "Healthcare",
    "Consumer",
    "Auto",
    "Crypto",
)

# Approximate credit spread in decimal yield (e.g., 0.0050 = 50 bps) per rating index.
_BASE_SPREAD_BY_RANK: dict[int, float] = {
    0: 0.0040,   # AAA
    1: 0.0065,   # AA+
    2: 0.0080,   # AA
    3: 0.0095,   # AA-
    4: 0.0120,   # A+
    5: 0.0145,   # A
    6: 0.0170,   # A-
    7: 0.0210,   # BBB+
    8: 0.0250,   # BBB
    9: 0.0290,   # BBB-
    10: 0.0380,  # BB+
    11: 0.0450,  # BB
    12: 0.0520,  # BB-
    13: 0.0620,  # B+
    14: 0.0720,  # B
    15: 0.0850,  # B-
    16: 0.1100,  # CCC
    17: 0.1400,  # CC
    18: 0.1800,  # C
    19: 0.3500,  # D
}

_MIN_PRICE_PAISE = 100  # Rs 1.00 floor so prices never go negative or zero


class ShockType(str, Enum):
    """Supported market shock event types."""

    RATING_DOWNGRADE = "RATING_DOWNGRADE"
    SURPRISE_DEFAULT = "SURPRISE_DEFAULT"
    RATE_SPIKE = "RATE_SPIKE"
    LIQUIDITY_SQUEEZE = "LIQUIDITY_SQUEEZE"


class ShockEvent(BaseModel):
    """Configurable market shock scheduled for a specific trading day."""

    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=1)
    shock_type: ShockType
    target_bond_id: str | None = None
    notches: int = Field(default=3, ge=1, le=15)
    rate_delta: Decimal = Field(default=Decimal("0.015"))
    duration_days: int = Field(default=5, ge=1)


def _round_paise(value: float) -> int:
    """Round a floating-point paise value using round-half-even, floored at _MIN_PRICE_PAISE."""
    rounded = int(Decimal(str(round(value, 4))).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))
    return max(_MIN_PRICE_PAISE, rounded)


class MarketSimulator:
    """Deterministic, seed-driven bond market simulator."""

    def __init__(
        self,
        seed: int = 42,
        num_bonds: int = 28,
        total_days: int = 504,
        shocks: list[ShockEvent] | None = None,
    ) -> None:
        if not 25 <= num_bonds <= 30:
            raise ValueError(f"num_bonds must be between 25 and 30, got {num_bonds}")
        self.seed = seed
        self.num_bonds = num_bonds
        self.total_days = total_days
        self._rng = np.random.default_rng(seed)
        self._base_rate = 0.065  # 6.50% starting risk-free rate
        self._day = 0

        self._bonds: dict[str, Bond] = self._generate_universe()
        self._spreads: dict[str, float] = {
            bid: _BASE_SPREAD_BY_RANK[RATING_RANK[b.rating]] for bid, b in self._bonds.items()
        }
        self._illiquid_until: dict[str, int] = {}
        self._defaulted: set[str] = set()
        self.shocks: list[ShockEvent] = (
            list(shocks) if shocks is not None else self._default_shocks()
        )
        self.triggered_shocks: list[ShockEvent] = []

    def _generate_universe(self) -> dict[str, Bond]:
        """Create 25-30 diverse bonds from the seeded RNG."""
        # Weight ratings toward investment grade with a realistic HY tail (no D at day 0).
        candidate_ratings = [
            Rating.AAA, Rating.AA_PLUS, Rating.AA, Rating.AA_MINUS,
            Rating.A_PLUS, Rating.A, Rating.A_MINUS,
            Rating.BBB_PLUS, Rating.BBB, Rating.BBB_MINUS,
            Rating.BB_PLUS, Rating.BB, Rating.B_PLUS,
        ]
        rating_probs = np.array(
            [0.14, 0.10, 0.12, 0.08, 0.10, 0.10, 0.08, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02]
        )
        rating_probs /= rating_probs.sum()

        bonds: dict[str, Bond] = {}
        for idx in range(self.num_bonds):
            bond_id = f"BOND-{idx + 1:03d}"
            # Ensure first few bonds cover safe AAA/AA and at least one BBB/HY for diversity.
            if idx == 0:
                rating = Rating.AAA
            elif idx == 1:
                rating = Rating.AA
            elif idx == 2:
                rating = Rating.BBB
            else:
                r_idx = int(self._rng.choice(len(candidate_ratings), p=rating_probs))
                rating = candidate_ratings[r_idx]

            sector = SECTORS[idx % len(SECTORS)]
            # Keep Crypto/Venture rare (only 1 bond if idx hits it)
            if sector == "Crypto" and idx > len(SECTORS):
                sector = "Financials"

            spread = _BASE_SPREAD_BY_RANK[RATING_RANK[rating]]
            raw_coupon = self._base_rate + spread + float(self._rng.uniform(-0.005, 0.01))
            coupon_float = round(raw_coupon, 4)
            coupon = Decimal(str(max(0.03, min(0.18, coupon_float))))
            maturity_float = round(float(self._rng.uniform(2.5, 12.0)), 2)
            maturity = Decimal(str(maturity_float))

            par_paise = 100_000  # Rs 1000.00 face value
            init_price = _round_paise(par_paise * (1.0 + float(self._rng.uniform(-0.03, 0.03))))

            bonds[bond_id] = Bond(
                id=bond_id,
                issuer=f"{sector}-Corp-{idx + 1:02d}",
                sector=sector,
                rating=rating,
                coupon=coupon,
                maturity=maturity,
                price=init_price,
                is_liquid=True,
            )
        return bonds

    def _default_shocks(self) -> list[ShockEvent]:
        """Generate a seed-driven shock schedule across the 504-day horizon."""
        bond_ids = list(self._bonds.keys())
        ig_candidates = [
            bid
            for bid, b in self._bonds.items()
            if RATING_RANK[b.rating] <= RATING_RANK[Rating.BBB]
        ]
        downgrade_target = (
            str(self._rng.choice(ig_candidates)) if ig_candidates else bond_ids[0]
        )
        default_candidates = [bid for bid in bond_ids if bid != downgrade_target]
        default_target = str(self._rng.choice(default_candidates))
        liq_target = str(self._rng.choice([bid for bid in bond_ids if bid != default_target]))

        return [
            ShockEvent(
                day=int(self._rng.integers(60, 140)),
                shock_type=ShockType.RATING_DOWNGRADE,
                target_bond_id=downgrade_target,
                notches=4,
            ),
            ShockEvent(
                day=int(self._rng.integers(160, 260)),
                shock_type=ShockType.RATE_SPIKE,
                rate_delta=Decimal("0.015"),
            ),
            ShockEvent(
                day=int(self._rng.integers(280, 380)),
                shock_type=ShockType.LIQUIDITY_SQUEEZE,
                target_bond_id=liq_target,
                duration_days=5,
            ),
            ShockEvent(
                day=int(self._rng.integers(390, 470)),
                shock_type=ShockType.SURPRISE_DEFAULT,
                target_bond_id=default_target,
            ),
        ]

    def current_snapshot(self) -> MarketSnapshot:
        """Return the current day's immutable `MarketSnapshot`."""
        return MarketSnapshot(
            day=self._day,
            base_rate=Decimal(str(round(self._base_rate, 6))),
            bonds=dict(self._bonds),
        )

    def _apply_shocks(self, day: int) -> float:
        """Apply any shocks scheduled for `day` and return exogenous rate jump."""
        rate_jump = 0.0
        for shock in self.shocks:
            if shock.day != day:
                continue
            self.triggered_shocks.append(shock)
            if shock.shock_type == ShockType.RATE_SPIKE:
                rate_jump += float(shock.rate_delta)
            elif shock.shock_type == ShockType.RATING_DOWNGRADE and shock.target_bond_id:
                bond = self._bonds.get(shock.target_bond_id)
                if bond is not None and bond.id not in self._defaulted:
                    new_rank = min(len(RATING_ORDER) - 2, RATING_RANK[bond.rating] + shock.notches)
                    new_rating = RATING_ORDER[new_rank]
                    self._spreads[bond.id] = _BASE_SPREAD_BY_RANK[new_rank]
                    self._bonds[bond.id] = bond.model_copy(update={"rating": new_rating})
            elif shock.shock_type == ShockType.SURPRISE_DEFAULT and shock.target_bond_id:
                bond = self._bonds.get(shock.target_bond_id)
                if bond is not None:
                    self._defaulted.add(bond.id)
                    self._spreads[bond.id] = _BASE_SPREAD_BY_RANK[RATING_RANK[Rating.D]]
                    recovery_price = _round_paise(bond.price * 0.25)
                    self._bonds[bond.id] = bond.model_copy(
                        update={"rating": Rating.D, "price": recovery_price, "is_liquid": False}
                    )
            elif shock.shock_type == ShockType.LIQUIDITY_SQUEEZE and shock.target_bond_id:
                bond = self._bonds.get(shock.target_bond_id)
                if bond is not None:
                    self._illiquid_until[bond.id] = day + shock.duration_days
                    self._bonds[bond.id] = bond.model_copy(update={"is_liquid": False})
        return rate_jump

    def step(self) -> MarketSnapshot:
        """Advance the market by 1 trading day and return the updated `MarketSnapshot`."""
        self._day += 1
        dt = 1.0 / 252.0

        # Restore liquidity for expired squeezes
        for bid, until_day in list(self._illiquid_until.items()):
            if self._day >= until_day and bid not in self._defaulted:
                self._illiquid_until.pop(bid)
                bond = self._bonds[bid]
                self._bonds[bid] = bond.model_copy(update={"is_liquid": True})

        # Mean-reverting rate step + any rate spike shock
        rate_jump = self._apply_shocks(self._day)
        kappa, theta, sigma_r = 0.5, 0.065, 0.012
        delta_rate = (
            kappa * (theta - self._base_rate) * dt
            + sigma_r * np.sqrt(dt) * float(self._rng.normal())
            + rate_jump
        )
        self._base_rate = max(0.01, min(0.20, self._base_rate + delta_rate))

        # Update each bond's price = rate component + credit spread component + noise
        for bid, bond in list(self._bonds.items()):
            new_maturity = max(Decimal("0.10"), bond.maturity - Decimal("0.004"))
            if bid in self._defaulted:
                # Defaulted bond trades around distressed recovery with small noise
                noise_ret = float(self._rng.normal(0.0, 0.005))
                new_price = _round_paise(bond.price * (1.0 + noise_ret))
                self._bonds[bid] = bond.model_copy(
                    update={"price": new_price, "maturity": new_maturity}
                )
                continue

            rank = RATING_RANK[bond.rating]
            target_spread = _BASE_SPREAD_BY_RANK[rank]
            old_spread = self._spreads[bid]
            spread_drift = 0.1 * (target_spread - old_spread)
            spread_noise = 0.0005 * float(self._rng.normal())
            new_spread = max(0.001, old_spread + spread_drift + spread_noise)
            delta_spread = new_spread - old_spread
            self._spreads[bid] = new_spread

            duration = min(float(bond.maturity), 10.0) * 0.75
            rate_component = -duration * delta_rate
            spread_component = -duration * delta_spread
            carry = (float(bond.coupon) * dt) * 0.25
            noise = 0.0025 * float(self._rng.normal())

            pct_change = rate_component + spread_component + carry + noise
            new_price = _round_paise(bond.price * (1.0 + pct_change))
            self._bonds[bid] = bond.model_copy(
                update={"price": new_price, "maturity": new_maturity}
            )

        return self.current_snapshot()
