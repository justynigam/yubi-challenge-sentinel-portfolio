"""Deterministic ResearchAgent for daily bond scoring."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, ConfigDict

from src.models import RATING_RANK, Bond, MarketSnapshot, Rating


class BondScore(BaseModel):
    """Daily research score breakdown for a single bond."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    score: float
    spread_score: float
    rating_trend: float
    momentum: float
    maturity_risk: float


class ResearchAgent:
    """Scores each bond daily using spread, rating trend, momentum, and maturity risk."""

    def __init__(self, momentum_window: int = 5) -> None:
        self._momentum_window = momentum_window
        self._price_history: dict[str, deque[int]] = {}
        self._prev_ratings: dict[str, Rating] = {}

    def score_universe(self, snapshot: MarketSnapshot) -> dict[str, BondScore]:
        """Compute deterministic daily scores for every bond in `snapshot`."""
        scores: dict[str, BondScore] = {}
        base_rate = float(snapshot.base_rate)

        for bond_id in sorted(snapshot.bonds):
            bond = snapshot.bonds[bond_id]
            history = self._price_history.setdefault(
                bond_id, deque(maxlen=self._momentum_window)
            )
            momentum = self._compute_momentum(bond.price, history)
            history.append(bond.price)

            prev_rating = self._prev_ratings.get(bond_id, bond.rating)
            rating_trend = float(RATING_RANK[prev_rating] - RATING_RANK[bond.rating]) * 0.5
            self._prev_ratings[bond_id] = bond.rating

            spread_score = self._compute_spread_score(bond, base_rate)
            maturity_risk = self._compute_maturity_risk(bond, base_rate)
            total = spread_score + rating_trend + momentum - maturity_risk

            scores[bond_id] = BondScore(
                bond_id=bond_id,
                score=round(total, 6),
                spread_score=round(spread_score, 6),
                rating_trend=round(rating_trend, 6),
                momentum=round(momentum, 6),
                maturity_risk=round(maturity_risk, 6),
            )

        return scores

    @staticmethod
    def _compute_momentum(current_price: int, history: deque[int]) -> float:
        if not history:
            return 0.0
        oldest = history[0]
        if oldest <= 0:
            return 0.0
        return ((current_price - oldest) / oldest) * 10.0

    @staticmethod
    def _compute_spread_score(bond: Bond, base_rate: float) -> float:
        rank = RATING_RANK[bond.rating]
        if bond.rating == Rating.D:
            return -10.0
        excess_coupon = max(0.0, float(bond.coupon) - base_rate)
        quality_penalty = max(0.0, (rank - 6) * 0.08)
        return (excess_coupon * 25.0) - quality_penalty

    @staticmethod
    def _compute_maturity_risk(bond: Bond, base_rate: float) -> float:
        mat = float(bond.maturity)
        rate_sensitivity = max(0.0, base_rate - 0.05) * 5.0
        return (mat / 15.0) * (0.3 + rate_sensitivity)
