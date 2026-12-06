# Autonomous Portfolio Management System (Yubi Challenge P5)

A deterministic, multi-agent fixed-income portfolio management system that manages 50 distinct client accounts across 504 trading days (2 years) with **zero compliance breaches** and **zero unsuitable trades**. Agents can only emit unverified `Proposal` objects; a pure-Python **Compliance Gate** is the sole component capable of minting `ApprovedOrder` instances, and the `Executor` rejects anything else at runtime while persisting every decision and execution to an append-only SQLite audit log verified by an independent replay checker.

## Architecture

![Autonomous Portfolio Management Architecture](docs/architecture.png)

## Quick Start

**Local (`uv` / `make`):**
```bash
make run
# Or without make:
uv run python -m src.cli run
# Custom seed / horizon / clients:
uv run python -m src.cli run --seed 123 --days 504 --clients 100
# Standalone audit replay verification:
uv run python -m src.cli verify
```

**Docker:**
```bash
make docker-run
# Or directly:
docker build -t yubi-p5 .
docker run --rm yubi-p5
# With custom flags:
docker run --rm yubi-p5 uv run --no-dev python -m src.cli run --seed 999 --clients 100
```

Outputs are written to `results/summary.json`, `results/nav_comparison.png`, and `results/audit.db`, and a Rich summary dashboard is printed to the terminal.

## How It Works

Every trading day (`src/engine.py`) executes the same deterministic pipeline:

| Stage | Module | Responsibility |
| --- | --- | --- |
| 1. Market Step | `src/simulator.py` | Updates 28 bond prices (rate + credit spread + noise) and applies scheduled shocks |
| 2. Drift Check | `src/engine.py` | Calls `portfolio_breaches()`; emits corrective `SELL` proposals for market/downgrade breaches |
| 3. Research | `src/agents/research.py` | Deterministically scores every bond on spread, rating trend, momentum, and maturity risk |
| 4. Strategy | `src/agents/strategy.py` | Proposes `BUY`/`SELL` trades toward profile targets (intentionally naive about rules) |
| 5. Compliance Gate | `src/compliance.py` | Pure-Python post-trade check; mints `ApprovedOrder` (via private `_GATE_TOKEN`) or `Rejection` |
| 6. Execution | `src/agents/executor.py` | Accepts **only** `ApprovedOrder`; updates cash and holdings atomically in SQLite (`WAL` mode) |
| 7. Audit & Replay | `src/audit.py` | Appends every decision/execution/state; `verify_audit_log()` recomputes from Day 0 |

- **Money math:** All cash, bond prices, and trade values use **integer paise** (`1 INR = 100 paise`) with round-half-even rounding and exact `Decimal` cross-multiplication (`post_val <= limit * post_nav`), eliminating floating-point drift.
- **No LLM required:** Runs 100% deterministically with zero API keys. `CachedLLMNarrator` (`src/agents/narrator.py`) is an optional, disk-cached rationale-only wrapper with a `DeterministicNarrator` fallback.

## Market & Client Simulation

- **Market (`src/simulator.py`):** 28 synthetic bonds across varied ratings (`AAA`–`B+`), sectors, coupons, and maturities, with four configurable shock types (`RATING_DOWNGRADE`, `RATE_SPIKE`, `LIQUIDITY_SQUEEZE`, `SURPRISE_DEFAULT`) that propagate to `MarketSnapshot` on the exact day they occur.
- **Clients (`src/clients.py`):** 50 seeded clients across `LOW`, `MEDIUM`, and `HIGH` risk profiles, including four deliberate edge-case archetypes: tight cash buffer, near-concentration limit, a conservative client holding a `BBB` bond, and a ₹10 Cr `HIGH`-risk portfolio. All 50 start with zero breaches.

## Invariants & Test Suite

| Invariant | Test File |
| --- | --- |
| `ApprovedOrder` cannot be constructed outside the gate; `Executor` rejects raw `Proposal` | `tests/test_models.py`, `tests/test_agents.py` |
| Exact boundary (`limit - 1`, `limit`, `limit + 1`) enforcement for every rule | `tests/test_compliance.py` |
| No `ApprovedOrder` leaves a compliant portfolio in breach (500 Hypothesis examples) | `tests/test_properties.py` |
| Rogue agent spam (oversized, banned, negative, duplicates) blocked 100% | `tests/test_invariants_and_edges.py` |
| Edge cases: zero cash, empty portfolio, paise rounding, 100% concentration, mid-run YAML reload | `tests/test_invariants_and_edges.py` |
| Identical seed produces byte-identical audit logs; tampering fails replay | `tests/test_invariants_and_edges.py`, `tests/test_audit.py` |

Run the full 47-test suite and linter:
```bash
make test && make lint
# Or directly:
uv run pytest -v
uv run ruff check src tests
```

## Observed Results

| Run | Runtime | Proposals | Approved | Rejected | Drift Sells | Tradable Breaches | Replay OK | Managed vs. Buy & Hold Return | Managed vs. Buy & Hold Max DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed `42`, 50 clients (Local) | `12.81s` | `9,486` | `6,782` | `2,704` | `645` | `0` | `True` | `-1.25%` vs. `-4.21%` | `-8.06%` vs. `-11.10%` |
| Seed `42`, 50 clients (Docker) | `6.65s` | `9,486` | `6,782` | `2,704` | `645` | `0` | `True` | `-1.25%` vs. `-4.21%` | `-8.06%` vs. `-11.10%` |
| Seed `999`, 50 clients (Unseen) | `7.44s` | `7,496` | `2,344` | `5,152` | `398` | `0` | `True` | `-2.10%` vs. `-0.83%` | `-7.39%` vs. `-9.16%` |
| Seed `123`, 100 clients (2x Scale) | `16.20s` | `15,811` | `6,765` | `9,046` | `1,834` | `0` | `True` | `+2.37%` vs. `-0.95%` | `-4.32%` vs. `-8.23%` |

## Editing Compliance Rules Live

All risk-profile limits live in [config/rules.yaml](config/rules.yaml) (`max_single_bond_weight`, `min_cash_buffer_pct`, `max_single_trade_pct`, `max_daily_turnover_pct`, `banned_sectors`, `banned_ratings`, `max_rating_band_weight`). Edit any limit and re-run `uv run python -m src.cli run`—no code changes required.

## Limitations

- **Illiquid shocks:** If a held bond suffers a `SURPRISE_DEFAULT` or `LIQUIDITY_SQUEEZE` (`is_liquid=False`), it cannot be sold until liquidity returns; the engine explicitly logs the exposure in `FlaggedEvent` rather than hiding it (`tradable_breaches` remains `0`).
- **Synthetic market:** Bond prices follow a seeded rate + credit-spread + noise model rather than historical tick data.
- **Single-node persistence:** SQLite (`WAL` mode) runs in ~7–16s for 50–100 clients; scaling to 500+ clients or 5,000+ bonds requires Polars vectorization, worker sharding, and PostgreSQL.
