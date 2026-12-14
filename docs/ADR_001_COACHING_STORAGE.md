# ADR 001: Dedicated Versioned SQLite Store for PR 09 Coaching Workflows

- **Status:** Accepted (2026-12-14, PR 09)
- **Scope:** Development plans (`coaching_plans`), coaching sessions (`coaching_sessions`), plan reviews (`coaching_plan_reviews`), idempotency keys (`idempotency_records`), and call-deletion tombstones (`deleted_call_tombstones`).

## Context

`CallStore` currently persists individual call records as atomic JSON files under `{state_dir}/calls/{call_id}.json`, including immutable `assessment_revisions` and `coach_reviews` (added in PR 08). PR 09 introduces longitudinal coaching entities spanning multiple calls (`before`/`after` cohorts, session checkpoints locking baselines, and plan review decisions) with strict idempotency, optimistic concurrency, and restart-safe deletion cascades.

Migrating existing `CallStore` JSON files in PR 09 would couple longitudinal coaching delivery to a full backfill/migration of historical call records.

## Decision

1. Keep existing JSON `CallStore` intact in PR 09 without migrating historical call files.
2. Introduce a `CoachingStorage` protocol implemented by `SQLiteCoachingStore` (`src/core/coaching_store.py`), storing new longitudinal coaching entities in `{state_dir}/coaching/coaching.db`.
3. Enable `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA user_version = 1`, and wrap multi-table writes (plan creation + idempotency record, session creation + baseline lock, plan review + revision increment, and call deletion tombstones) in explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions.
4. Store only lightweight references (`call_id`, `turn_id`, `occurred_at`, booleans/enums) rather than duplicated transcript text or quotes, and never store coach notes or raw quotes in browser `localStorage`.
5. Support idempotent `purge_call_references(call_id)` backed by `deleted_call_tombstones` so resumed/retried `DELETE /calls/{call_id}` requests strip deleted references, mark affected comparisons stale for recalculation, and prevent deleted calls from resurrecting.

## Consequences

- Multi-record coaching writes acquire transactional atomicity and restart durability immediately with zero external DB dependency for a local operator.
- Recomputing `GET /coaching/plans/{plan_id}/progress` reads verified call attribution and reports from `CallStore.iter_all()` filtered by `deleted_call_tombstones`.
- A future migration of `CallStore` into the same SQLite database remains straightforward via `PRAGMA user_version` schema evolution behind `CoachingStorage`.
