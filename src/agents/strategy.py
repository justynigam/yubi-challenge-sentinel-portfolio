"""StrategyAgent: generates BUY/SELL rebalance proposals toward target allocations.

Intentionally naive about detailed compliance rules—the deterministic Compliance
Gate is the sole safety boundary that validates post-trade limits.
"""

from __future__ import annotations

from src.agents.narrator import DeterministicNarrator, Narrator
from src.agents.research import BondScore
from src.models import Bond, Client, MarketSnapshot, Proposal, RiskProfile, Side

_TARGET_INVESTED_PCT: dict[RiskProfile, float] = {
    RiskProfile.LOW: 0.85,
    RiskProfile.MEDIUM: 0.92,
    RiskProfile.HIGH: 0.96,
}


class StrategyAgent:
    """Proposes rebalance trades per client based on daily ResearchAgent scores."""

    def __init__(self, narrator: Narrator | None = None, rebalance_interval: int = 5) -> None:
        self._narrator: Narrator = narrator or DeterministicNarrator()
        self._rebalance_interval = rebalance_interval

    def propose_for_client(
        self,
        client: Client,
        snapshot: MarketSnapshot,
        scores: dict[str, BondScore],
    ) -> list[Proposal]:
        """Emit 0..2 deterministic trade proposals for `client` on `snapshot.day`."""
        # Rebalance periodically (staggered by client ID) to avoid unnecessary churn
        client_num = int("".join(ch for ch in client.id if ch.isdigit()) or "0")
        if snapshot.day % self._rebalance_interval != (client_num % self._rebalance_interval):
            return []

        holdings_val = sum(
            qty * snapshot.bonds[bid].price
            for bid, qty in client.holdings.items()
            if bid in snapshot.bonds
        )
        nav = client.cash + holdings_val
        if nav <= 0:
            return []

        proposals: list[Proposal] = []
        seq = 0

        # 1. Sell weakest held bond if its score is negative and liquid
        ranked_held = sorted(
            (
                (scores[bid].score, bid, qty)
                for bid, qty in client.holdings.items()
                if bid in scores and bid in snapshot.bonds and snapshot.bonds[bid].is_liquid
            ),
            key=lambda item: (item[0], item[1]),
        )
        if ranked_held and ranked_held[0][0] < 0.0:
            _, weak_bid, held_qty = ranked_held[0]
            sell_qty = max(1, held_qty // 2)
            seq += 1
            proposals.append(
                self._make_proposal(
                    day=snapshot.day,
                    seq=seq,
                    client=client,
                    bond=snapshot.bonds[weak_bid],
                    side=Side.SELL,
                    quantity=sell_qty,
                )
            )

        # 2. Buy top-scored liquid bond if cash exceeds target reserve
        target_invested = _TARGET_INVESTED_PCT[client.risk_profile] * nav
        excess_investable = (holdings_val + 0) - target_invested
        if excess_investable < 0 and client.cash > 0:
            budget = min(int(-excess_investable * 0.5), int(nav * 0.12), client.cash)
            ranked_candidates = sorted(
                (
                    (s.score, bid)
                    for bid, s in scores.items()
                    if bid in snapshot.bonds and snapshot.bonds[bid].is_liquid
                ),
                key=lambda item: (-item[0], item[1]),
            )
            if ranked_candidates:
                _, top_bid = ranked_candidates[0]
                top_bond = snapshot.bonds[top_bid]
                buy_qty = budget // top_bond.price
                if buy_qty > 0:
                    seq += 1
                    proposals.append(
                        self._make_proposal(
                            day=snapshot.day,
                            seq=seq,
                            client=client,
                            bond=top_bond,
                            side=Side.BUY,
                            quantity=buy_qty,
                        )
                    )

        return proposals

    def _make_proposal(
        self,
        *,
        day: int,
        seq: int,
        client: Client,
        bond: Bond,
        side: Side,
        quantity: int,
    ) -> Proposal:
        draft = Proposal(
            id=f"P-{day:03d}-{client.id}-{seq:02d}",
            client_id=client.id,
            bond_id=bond.id,
            side=side,
            quantity=quantity,
        )
        rationale = self._narrator.narrate(draft, bond, client)
        return draft.model_copy(update={"rationale": rationale})
