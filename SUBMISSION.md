**Submission Header:** Problem 5 — Autonomous Portfolio Management System  
**Candidate Name:** Nigam Prasad Lenka  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11432  
**GitHub Repository Link:** https://github.com/justynigam/yubi-challenge-sentinel-portfolio  
**Target Commit Hash:** 2a8ce9eb2d241a7b0b857e8ac033d4507725cda5

---

## 1. Problem Definition
Manage 50 distinct client bond portfolios continuously over 504 simulated trading days (2 years) with **zero compliance breaches** and **zero unsuitable trades** under market shocks (rating downgrades, rate spikes, liquidity squeezes, surprise defaults), while remaining deterministic, auditable, and runnable without any LLM or API key.

## 2. Solution Approach with Use Case
**User workflow (step-by-step):**
1. **Configure:** Edit risk limits in `config/rules.yaml` (`LOW`, `MEDIUM`, `HIGH`).
2. **Simulate:** `uv run python -m src.cli run` generates 28 bonds and 50 compliant clients from `--seed`.
3. **Daily Loop:** Each day advances market prices/shocks -> checks portfolio drift (`portfolio_breaches`) and emits corrective `SELL`s -> `ResearchAgent` scores bonds -> `StrategyAgent` proposes trades -> pure-Python **Compliance Gate** approves or rejects -> `Executor` settles `ApprovedOrder`s atomically in SQLite -> post-day check asserts zero tradable breaches.
4. **Verify & Inspect:** `verify_audit_log()` replays all decisions/executions from Day 0 and prints a Rich summary + `results/summary.json` + `results/nav_comparison.png`.

**Example:** A LOW-risk client's bond rallies past 15%, so the drift check emits a SELL and the gate approves it.

**Key Decision Trade-off:** Separating alpha (`StrategyAgent`, allowed to be naive) from safety (`compliance.py`) trades slightly higher rejection volume for provable, single-chokepoint safety.

## 3. User Interface Design
A Typer CLI (`src/cli.py`) renders a Rich terminal dashboard (breach status, gate approvals/rejections by reason code, Managed vs. Buy-and-Hold table) and exports `results/summary.json`, `results/nav_comparison.png`, and `results/audit.db`, plus a standalone `verify` command.

## 4. System Architecture & Technical Approach
- **Domain & Math Formulation:** All cash and bond prices use **integer paise** (`1 INR = 100 paise`, round-half-even) to eliminate float drift. Post-trade limits use exact `Decimal` cross-multiplication (`post_val <= limit * post_nav`). Market prices combine a mean-reverting Vasicek-like rate step, rating-linked credit spreads, and Gaussian noise.
- **Primitives:** Frozen Pydantic v2 models (`_GATE_TOKEN` blocks `ApprovedOrder` construction outside `compliance.py`), custom deterministic engine (`src/engine.py`, chosen over LangGraph for strict ordering and zero framework overhead), Polars + NumPy for metrics, and append-only SQLite (`WAL` mode) for state and audit.

![Autonomous Portfolio Management Architecture](docs/architecture.png)

## 5. Invariants, Concurrency & Edge Conditions
- **Non-negotiable Invariants:** Only `compliance.check()` can mint `ApprovedOrder`; `Executor.execute()` enforces `isinstance(order, ApprovedOrder)`; all cash/holdings remain non-negative; `verify_audit_log()` independently confirms `0` tradable breaches.
- **Edge Cases Tested (47 tests):** 500 Hypothesis property examples, rogue-agent spam (100% blocked), zero cash, empty portfolio, odd-paisa rounding, duplicate IDs, 100% concentration start, simultaneous multi-trade combined breach, mid-run `rules.yaml` reload, overnight illiquid default (logged as `FlaggedEvent`), and tampered-DB detection.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.13.7, Windows 11, pinned `uv.lock`, 504 trading days, 28 bonds, zero-trade Buy-and-Hold baseline on identical market paths.
- **Default Run (`--seed 42 --clients 50`):** `12.98s` wall-clock; `9,486` proposals -> `6,782` approved (`645` corrective sells), `2,704` rejected; `0` tradable breaches; `Replay OK=True` (`505` days, `6,782` executions). Managed vs. Buy-and-Hold: `-1.25%` vs. `-4.21%` avg return (`+296 bps`), `-8.06%` vs. `-11.10%` max drawdown (`304 bps` protection), Sharpe `-2.033` vs. `-1.507` (harsh shock-heavy simulation; the goal is compliance, not alpha).
- **Unseen Seed (`--seed 999 --clients 50`):** `7.44s`; `0` tradable breaches; `Replay OK=True`; max drawdown `-7.39%` vs. `-9.16%`.
- **2x Scale (`--seed 123 --clients 100`):** `16.20s`; `0` tradable breaches; `Replay OK=True`; Managed `+2.37%` vs. `-0.95%` Buy-and-Hold.
- **Test Suite:** `47 passed` in `17.61s`.

## 7. Trade-Off Analysis & Scalability Limits
Using a Python daily loop and SQLite gives single-process simplicity and sub-15s runs at 50–100 clients, at the cost of single-writer concurrency. At **10x scale** (500 clients / 5,000 bonds), bottlenecks are: (1) Python per-client/per-bond loops, (2) SQLite write-lock contention, and (3) repeated `portfolio_breaches` scans. **Remediation:** vectorize scoring and exposure matrices in Polars, shard clients across worker processes, and migrate persistence to PostgreSQL with batched daily commits.

## 8. AI Assistance Audit Log (Mandatory)
**AI Utilities Used (Development Review Only — Zero Runtime LLM Calls):** Claude and Gemini LLM assistants (used for debugging and edge-case test review; runtime runs 100% deterministically with no LLM API).
1. **Illiquid Rating-Band Breach & Pass-ID Collision (Phase 6):** A `SURPRISE_DEFAULT` test (`rating=D`, `is_liquid=False`) triggered `18` false tradable breaches and `18` `DUPLICATE_PROPOSAL` errors. Diagnosis: `portfolio_breaches()` emitted a `"D"` `RATING_BAND_LIMIT` with `bond_id=None`, misclassified by `engine.py` as tradable, while the 2-pass drift loop reused proposal IDs. Fix: checked band-level illiquidity and added `pass_idx` to corrective IDs.
2. **SQLite `fsync` Bottleneck (Phase 9):** Initial 504-day CLI run took `741.04s` due to `6,782` individual `synchronous=FULL` NTFS commits. Fix: enabled `WAL` + `synchronous=NORMAL` in `Executor` and added `day` indexes in `audit.py`, cutting runtime to `12.98s`.
