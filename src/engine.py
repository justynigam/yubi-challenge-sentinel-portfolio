"""Daily simulation engine with drift protection and post-day compliance assertions."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.agents.executor import Executor
from src.agents.narrator import Narrator
from src.agents.research import ResearchAgent
from src.agents.strategy import StrategyAgent
from src.compliance import (
    PortfolioBreach,
    RuleSet,
    check,
    compute_nav,
    load_rules,
    portfolio_breaches,
)
from src.models import (
    ApprovedOrder,
    Client,
    MarketSnapshot,
    Proposal,
    ReasonCode,
    Rejection,
    Side,
    rating_band,
)
from src.simulator import MarketSimulator


class FlaggedEvent(BaseModel):
    """Unresolvable compliance event (e.g. illiquid bond blocking corrective sell)."""

    model_config = ConfigDict(frozen=True)

    day: int
    client_id: str
    bond_id: str | None
    reason_code: ReasonCode
    details: str


class DailyNavRecord(BaseModel):
    """End-of-day Net Asset Value snapshot for a single client."""

    model_config = ConfigDict(frozen=True)

    day: int
    client_id: str
    nav: int
    cash: int


class SimulationResult(BaseModel):
    """Summary output returned by `SimulationEngine.run()`."""

    model_config = ConfigDict(frozen=True)

    seed: int
    total_days: int
    num_clients: int
    proposals_made: int
    approved_count: int
    rejected_count: int
    corrective_proposals: int
    corrective_approved: int
    flagged_events: list[FlaggedEvent]
    tradable_breaches: int
    nav_history: list[DailyNavRecord]
    final_clients: list[Client]
    rejection_counts: dict[str, int]


def _build_corrective_proposals(
    client: Client,
    breaches: list[PortfolioBreach],
    snapshot: MarketSnapshot,
    rules: RuleSet,
    pass_idx: int = 0,
) -> list[Proposal]:
    """Generate deterministic corrective SELL proposals to cure active breaches."""
    if not breaches or not client.holdings:
        return []

    nav = compute_nav(client, snapshot)
    if nav <= 0:
        return []

    profile_rules = rules.profiles[client.risk_profile]
    sell_targets: dict[str, int] = {}
    seq = 0

    def _add_sell(bond_id: str, qty: int) -> None:
        held = client.holdings.get(bond_id, 0)
        if held <= 0 or qty <= 0:
            return
        sell_targets[bond_id] = min(held, max(sell_targets.get(bond_id, 0), qty))

    for breach in breaches:
        if breach.reason_code in (
            ReasonCode.BANNED_RATING,
            ReasonCode.UNSUITABLE_FOR_PROFILE,
            ReasonCode.BANNED_SECTOR,
            ReasonCode.CLIENT_RESTRICTION,
        ) and breach.bond_id:
            _add_sell(breach.bond_id, client.holdings.get(breach.bond_id, 0))

        elif breach.reason_code == ReasonCode.CONCENTRATION_LIMIT and breach.bond_id:
            bond = snapshot.bonds.get(breach.bond_id)
            if bond is not None:
                eff_max = profile_rules.max_single_bond_weight
                if client.max_single_bond_weight is not None:
                    eff_max = min(eff_max, client.max_single_bond_weight)
                cap_val = int(eff_max * Decimal(nav))
                held_qty = client.holdings.get(breach.bond_id, 0)
                excess = (held_qty * bond.price) - cap_val
                if excess > 0:
                    qty = (excess + bond.price - 1) // bond.price
                    _add_sell(breach.bond_id, qty)

        elif breach.reason_code == ReasonCode.RATING_BAND_LIMIT and breach.band:
            cap_val = int(
                profile_rules.max_rating_band_weight.get(breach.band, Decimal("0")) * Decimal(nav)
            )
            band_bonds = [
                (bid, client.holdings[bid] * snapshot.bonds[bid].price)
                for bid in sorted(client.holdings)
                if bid in snapshot.bonds and rating_band(snapshot.bonds[bid].rating) == breach.band
            ]
            total_band = sum(val for _, val in band_bonds)
            excess = total_band - cap_val
            for bid, _pos_val in sorted(band_bonds, key=lambda x: (-x[1], x[0])):
                if excess <= 0:
                    break
                price = snapshot.bonds[bid].price
                qty = min(client.holdings[bid], (excess + price - 1) // price)
                _add_sell(bid, qty)
                excess -= qty * price

        elif breach.reason_code == ReasonCode.CASH_BUFFER:
            min_cash = int(profile_rules.min_cash_buffer_pct * Decimal(nav)) + 1
            deficit = min_cash - client.cash
            liquid_held = [
                (bid, client.holdings[bid] * snapshot.bonds[bid].price)
                for bid in sorted(client.holdings)
                if bid in snapshot.bonds and snapshot.bonds[bid].is_liquid
            ]
            for bid, _ in sorted(liquid_held, key=lambda x: (-x[1], x[0])):
                if deficit <= 0:
                    break
                price = snapshot.bonds[bid].price
                qty = min(client.holdings[bid], (deficit + price - 1) // price)
                _add_sell(bid, qty)
                deficit -= qty * price

    proposals: list[Proposal] = []
    for bid in sorted(sell_targets):
        seq += 1
        proposals.append(
            Proposal(
                id=f"C-{snapshot.day:03d}-{client.id}-{pass_idx}-{seq:02d}",
                client_id=client.id,
                bond_id=bid,
                side=Side.SELL,
                quantity=sell_targets[bid],
                rationale=f"Corrective sell for {bid} drift/downgrade breach",
                is_corrective=True,
            )
        )
    return proposals


class SimulationEngine:
    """Orchestrates the 504-day multi-agent portfolio management loop."""

    def __init__(
        self,
        *,
        simulator: MarketSimulator,
        clients: list[Client],
        rules: RuleSet,
        rules_path: Path | None = None,
        db_path: str | Path = ":memory:",
        narrator: Narrator | None = None,
        audit_log: Any | None = None,
        on_day_hook: Callable[[int, RuleSet], RuleSet] | None = None,
    ) -> None:
        self.simulator = simulator
        self.clients = list(clients)
        self.rules = rules
        self.rules_path = rules_path
        self.research = ResearchAgent()
        self.strategy = StrategyAgent(narrator=narrator)
        self.executor = Executor(db_path=db_path)
        self.audit_log = audit_log
        self.on_day_hook = on_day_hook

    def run(self, days: int | None = None) -> SimulationResult:
        """Execute the daily simulation loop and return full metrics and NAV history."""
        total_days = days if days is not None else self.simulator.total_days
        self.executor.seed_clients(self.clients, day=0)

        init_snap = self.simulator.current_snapshot()
        if self.audit_log is not None:
            self.audit_log.record_day_state(init_snap.day, self.clients, init_snap, self.rules)

        nav_history: list[DailyNavRecord] = [
            DailyNavRecord(
                day=0,
                client_id=c.id,
                nav=compute_nav(c, init_snap),
                cash=c.cash,
            )
            for c in self.clients
        ]

        proposals_made = 0
        approved_count = 0
        rejected_count = 0
        corrective_proposals = 0
        corrective_approved = 0
        tradable_breaches = 0
        flagged_events: list[FlaggedEvent] = []
        rejection_counts: dict[str, int] = {}
        seen_proposal_ids: set[str] = set()

        for _ in range(total_days):
            snapshot = self.simulator.step()
            if self.rules_path is not None:
                self.rules = load_rules(self.rules_path)
            if self.on_day_hook is not None:
                self.rules = self.on_day_hook(snapshot.day, self.rules)

            scores = self.research.score_universe(snapshot)
            next_clients: list[Client] = []

            for client in self.clients:
                current = client
                daily_turnover = 0

                # Step 2: Drift protection (run up to 2 passes if concentration shifts)
                for pass_idx in range(2):
                    breaches = portfolio_breaches(current, snapshot, self.rules)
                    if not breaches:
                        break
                    corr_props = _build_corrective_proposals(
                        current, breaches, snapshot, self.rules, pass_idx=pass_idx
                    )
                    if not corr_props:
                        break
                    any_executed = False
                    for prop in corr_props:
                        proposals_made += 1
                        corrective_proposals += 1
                        decision = check(
                            current,
                            prop,
                            snapshot,
                            self.rules,
                            daily_turnover_so_far=daily_turnover,
                            seen_proposal_ids=seen_proposal_ids,
                        )
                        seen_proposal_ids.add(prop.id)
                        if self.audit_log is not None:
                            self.audit_log.record_decision(snapshot.day, prop, decision)

                        if isinstance(decision, ApprovedOrder):
                            approved_count += 1
                            corrective_approved += 1
                            daily_turnover += decision.trade_value
                            current = self.executor.execute(current, decision, snapshot)
                            any_executed = True
                            if self.audit_log is not None:
                                self.audit_log.record_execution(snapshot.day, decision)
                        else:
                            assert isinstance(decision, Rejection)
                            rejected_count += 1
                            for rc in decision.reason_codes:
                                rejection_counts[rc.value] = rejection_counts.get(rc.value, 0) + 1
                            flagged_events.append(
                                FlaggedEvent(
                                    day=snapshot.day,
                                    client_id=current.id,
                                    bond_id=prop.bond_id,
                                    reason_code=decision.reason_codes[0],
                                    details=decision.details,
                                )
                            )
                    if not any_executed:
                        break

                # Step 3-5: Strategy proposals -> Compliance Gate -> Executor
                strat_props = self.strategy.propose_for_client(current, snapshot, scores)
                for prop in strat_props:
                    proposals_made += 1
                    decision = check(
                        current,
                        prop,
                        snapshot,
                        self.rules,
                        daily_turnover_so_far=daily_turnover,
                        seen_proposal_ids=seen_proposal_ids,
                    )
                    seen_proposal_ids.add(prop.id)
                    if self.audit_log is not None:
                        self.audit_log.record_decision(snapshot.day, prop, decision)

                    if isinstance(decision, ApprovedOrder):
                        approved_count += 1
                        daily_turnover += decision.trade_value
                        current = self.executor.execute(current, decision, snapshot)
                        if self.audit_log is not None:
                            self.audit_log.record_execution(snapshot.day, decision)
                    else:
                        assert isinstance(decision, Rejection)
                        rejected_count += 1
                        for rc in decision.reason_codes:
                            rejection_counts[rc.value] = rejection_counts.get(rc.value, 0) + 1

                # Step 6: Post-day compliance assertion
                remaining = portfolio_breaches(current, snapshot, self.rules)
                for b in remaining:
                    bond = snapshot.bonds.get(b.bond_id) if b.bond_id else None
                    band_illiquid = False
                    if b.band is not None:
                        held_in_band = [
                            snapshot.bonds[bid]
                            for bid in current.holdings
                            if bid in snapshot.bonds
                            and rating_band(snapshot.bonds[bid].rating) == b.band
                        ]
                        band_illiquid = bool(held_in_band) and all(
                            not hb.is_liquid for hb in held_in_band
                        )
                    if (bond is not None and not bond.is_liquid) or band_illiquid:
                        flagged_events.append(
                            FlaggedEvent(
                                day=snapshot.day,
                                client_id=current.id,
                                bond_id=b.bond_id,
                                reason_code=b.reason_code,
                                details=f"Illiquid bond prevents cure: {b.details}",
                            )
                        )
                    else:
                        tradable_breaches += 1

                # Step 7: Daily NAV snapshot
                nav_history.append(
                    DailyNavRecord(
                        day=snapshot.day,
                        client_id=current.id,
                        nav=compute_nav(current, snapshot),
                        cash=current.cash,
                    )
                )
                next_clients.append(current)

            self.clients = next_clients
            if self.audit_log is not None:
                self.audit_log.record_day_state(snapshot.day, self.clients, snapshot, self.rules)

        self.executor.close()
        return SimulationResult(
            seed=self.simulator.seed,
            total_days=total_days,
            num_clients=len(self.clients),
            proposals_made=proposals_made,
            approved_count=approved_count,
            rejected_count=rejected_count,
            corrective_proposals=corrective_proposals,
            corrective_approved=corrective_approved,
            flagged_events=flagged_events,
            tradable_breaches=tradable_breaches,
            nav_history=nav_history,
            final_clients=self.clients,
            rejection_counts=rejection_counts,
        )
