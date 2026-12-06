# AI Assistance Audit Log

Running log of mistakes, diagnoses, and fixes made during development.

## Entry 1 — Phase 6: Illiquid Rating-Band Breach & Corrective Pass ID Collision
- **What was wrong**: During `test_drift_protection_cures_downgrade_and_flags_illiquid_default`, a `SURPRISE_DEFAULT` (which sets `rating = D` and `is_liquid = False`) caused `tradable_breaches == 18` and 18 `DUPLICATE_PROPOSAL` rejections.
- **How it was diagnosed**:
  1. `portfolio_breaches()` emits both `BANNED_RATING` (with `bond_id`) and `RATING_BAND_LIMIT` for band `"D"` (with `bond_id=None, band="D"`). The engine's post-day check only inspected `b.bond_id` for illiquidity, misclassifying the `"D"` band breach as a tradable breach.
  2. The 2-pass drift-protection loop generated identical proposal IDs (`C-{day}-{client}-{seq}`) across pass 0 and pass 1 when pass 0's corrective sell was rejected due to illiquidity.
- **The fix**:
  1. Updated the post-day assertion in `src/engine.py` to check whether all held bonds in `b.band` are illiquid before counting a `RATING_BAND_LIMIT` breach as tradable.
  2. Included `pass_idx` in corrective proposal IDs (`C-{day}-{client}-{pass_idx}-{seq}`) and exited the drift loop early if no corrective order executed in a pass.

## Entry 2 — Phase 9: SQLite `fsync` Bottleneck During 504-Day Run (741.04s -> 12.98s)
- **What was wrong**: The first full 504-day, 50-client CLI run completed in `741.04s` (over 12 minutes), violating the `< 3 minutes` requirement.
- **How it was diagnosed**: `Executor` opened a disk-backed `state.db` with SQLite's default `DELETE` journal mode and `synchronous=FULL`, triggering a full NTFS `fsync` on every single one of the 6,782 `ApprovedOrder` commits.
- **The fix**: Enabled `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL` on disk-backed `Executor` connections in `src/agents/executor.py`, and added `day` indexes on `audit_executions` and `audit_decisions` in `src/audit.py`, cutting runtime to `12.98s`.

