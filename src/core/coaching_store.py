"""Transactional SQLite store behind `CoachingStorage` protocol (PR 09, ADR 001).

Stores longitudinal coaching plans, sessions, plan reviews, API idempotency
records, and call-deletion tombstones atomically without migrating `CallStore`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

from .call_identity import parse_aware_timestamp_utc
from .coaching_plans import (
    CreateCoachingPlanInput,
    CreateCoachingPlanReviewInput,
    CreateCoachingSessionInput,
    compute_plan_progress,
)

T = TypeVar("T")


class CoachingIdempotencyConflictError(ValueError):
    """Idempotency key was reused with a different request payload."""


class CoachingRevisionConflictError(ValueError):
    """Optimistic concurrency check failed on coaching plan revision."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CoachingStorage(Protocol):
    """Storage interface separating PR 09 persistence from `SQLiteCoachingStore`."""

    def create_plan(
        self,
        body: CreateCoachingPlanInput,
        *,
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]: ...

    def list_plans(self, *, agent_id: str | None = None) -> list[dict[str, Any]]: ...

    def get_plan(self, plan_id: str) -> dict[str, Any] | None: ...

    def record_session(
        self,
        plan_id: str,
        body: CreateCoachingSessionInput,
        *,
        calls: Sequence[dict[str, Any]],
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool] | None: ...

    def record_plan_review(
        self,
        plan_id: str,
        body: CreateCoachingPlanReviewInput,
        *,
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool] | None: ...

    def purge_call_references(self, call_id: str) -> set[str]: ...

    def list_deleted_call_ids(self) -> set[str]: ...

    def lookup_idempotency(
        self, *, scope: str, idempotency_key: str, request_payload: Any
    ) -> dict[str, Any] | None: ...

    def save_idempotency(
        self, *, scope: str, idempotency_key: str, request_payload: Any, response: dict[str, Any]
    ) -> None: ...


class SQLiteCoachingStore:
    """WAL-backed versioned SQLite store for coaching plans & idempotent workflows."""

    SCHEMA_VERSION = 1

    def __init__(self, state_dir: str | Path) -> None:
        self._dir = Path(state_dir) / "coaching"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._dir / "coaching.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self._db_path), isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS coaching_plans (
                        plan_id TEXT PRIMARY KEY,
                        revision INTEGER NOT NULL,
                        agent_id TEXT NOT NULL,
                        behavior TEXT NOT NULL,
                        status TEXT NOT NULL,
                        target_rate REAL NOT NULL,
                        metric_version TEXT NOT NULL,
                        baseline_start TEXT NOT NULL,
                        baseline_end TEXT NOT NULL,
                        follow_up_date TEXT NOT NULL,
                        exercise TEXT NOT NULL,
                        selection_rules_json TEXT NOT NULL,
                        baseline_snapshot_json TEXT,
                        last_progress_json TEXT,
                        calculation_revision INTEGER NOT NULL DEFAULT 1,
                        comparison_stale INTEGER NOT NULL DEFAULT 0,
                        stale_reasons_json TEXT NOT NULL DEFAULT '[]',
                        created_by TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS coaching_sessions (
                        session_id TEXT PRIMARY KEY,
                        plan_id TEXT NOT NULL REFERENCES coaching_plans(plan_id) ON DELETE CASCADE,
                        held_at TEXT NOT NULL,
                        agreement TEXT NOT NULL,
                        next_step TEXT NOT NULL,
                        next_check_in TEXT NOT NULL,
                        coach_id TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS coaching_plan_reviews (
                        review_id TEXT PRIMARY KEY,
                        plan_id TEXT NOT NULL REFERENCES coaching_plans(plan_id) ON DELETE CASCADE,
                        expected_revision INTEGER NOT NULL,
                        decision TEXT NOT NULL,
                        rationale TEXT NOT NULL,
                        reviewer_id TEXT NOT NULL,
                        changes_json TEXT NOT NULL,
                        reviewed_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS idempotency_records (
                        scope TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL,
                        request_hash TEXT NOT NULL,
                        response_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (scope, idempotency_key)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS deleted_call_tombstones (
                        call_id TEXT PRIMARY KEY,
                        deleted_at TEXT NOT NULL,
                        affected_plan_ids_json TEXT NOT NULL DEFAULT '[]'
                    )
                    """
                )
                cur.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _run_tx(self, fn: Callable[[sqlite3.Cursor], T]) -> T:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                out = fn(cur)
                cur.execute("COMMIT")
                return out
            except Exception:
                cur.execute("ROLLBACK")
                raise

    @staticmethod
    def _check_idempotency_cur(
        cur: sqlite3.Cursor,
        *,
        scope: str,
        idempotency_key: str,
        req_hash: str,
    ) -> dict[str, Any] | None:
        row = cur.execute(
            "SELECT request_hash, response_json FROM idempotency_records "
            "WHERE scope = ? AND idempotency_key = ?",
            (scope, idempotency_key),
        ).fetchone()
        if row is None:
            return None
        if str(row["request_hash"]) != req_hash:
            raise CoachingIdempotencyConflictError(
                f"Idempotency key {idempotency_key!r} reused with different payload"
            )
        loaded: dict[str, Any] = json.loads(str(row["response_json"]))
        return loaded

    @staticmethod
    def _write_idempotency_cur(
        cur: sqlite3.Cursor,
        *,
        scope: str,
        idempotency_key: str,
        req_hash: str,
        response: dict[str, Any],
    ) -> None:
        cur.execute(
            "INSERT INTO idempotency_records "
            "(scope, idempotency_key, request_hash, response_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                scope,
                idempotency_key,
                req_hash,
                json.dumps(response, ensure_ascii=False, sort_keys=True),
                _utc_now(),
            ),
        )

    @staticmethod
    def _row_to_plan(
        row: sqlite3.Row,
        *,
        sessions: list[dict[str, Any]] | None = None,
        reviews: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "plan_id": str(row["plan_id"]),
            "revision": int(row["revision"]),
            "agent_id": str(row["agent_id"]),
            "behavior": str(row["behavior"]),
            "status": str(row["status"]),
            "target_rate": float(row["target_rate"]),
            "metric_version": str(row["metric_version"]),
            "baseline_start": str(row["baseline_start"]),
            "baseline_end": str(row["baseline_end"]),
            "follow_up_date": str(row["follow_up_date"]),
            "exercise": str(row["exercise"]),
            "selection_rules": json.loads(str(row["selection_rules_json"])),
            "baseline_snapshot": (
                json.loads(str(row["baseline_snapshot_json"]))
                if row["baseline_snapshot_json"] is not None
                else None
            ),
            "last_progress": (
                json.loads(str(row["last_progress_json"]))
                if row["last_progress_json"] is not None
                else None
            ),
            "calculation_revision": int(row["calculation_revision"]),
            "comparison_stale": bool(row["comparison_stale"]),
            "stale_reasons": json.loads(str(row["stale_reasons_json"])),
            "created_by": str(row["created_by"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "sessions": sessions if sessions is not None else [],
            "reviews": reviews if reviews is not None else [],
        }

    @staticmethod
    def _load_plan_cur(cur: sqlite3.Cursor, plan_id: str) -> dict[str, Any] | None:
        row = cur.execute(
            "SELECT * FROM coaching_plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
        if row is None:
            return None
        sess_rows = cur.execute(
            "SELECT * FROM coaching_sessions WHERE plan_id = ? ORDER BY held_at ASC, created_at ASC",
            (plan_id,),
        ).fetchall()
        rev_rows = cur.execute(
            "SELECT * FROM coaching_plan_reviews WHERE plan_id = ? ORDER BY reviewed_at ASC",
            (plan_id,),
        ).fetchall()
        sessions = [
            {
                "session_id": str(sr["session_id"]),
                "plan_id": str(sr["plan_id"]),
                "held_at": str(sr["held_at"]),
                "agreement": str(sr["agreement"]),
                "next_step": str(sr["next_step"]),
                "next_check_in": str(sr["next_check_in"]),
                "coach_id": str(sr["coach_id"]),
                "created_at": str(sr["created_at"]),
            }
            for sr in sess_rows
        ]
        reviews = [
            {
                "review_id": str(rr["review_id"]),
                "plan_id": str(rr["plan_id"]),
                "expected_revision": int(rr["expected_revision"]),
                "decision": str(rr["decision"]),
                "rationale": str(rr["rationale"]),
                "reviewer_id": str(rr["reviewer_id"]),
                "changes": json.loads(str(rr["changes_json"])),
                "reviewed_at": str(rr["reviewed_at"]),
            }
            for rr in rev_rows
        ]
        return SQLiteCoachingStore._row_to_plan(row, sessions=sessions, reviews=reviews)

    def create_plan(
        self,
        body: CreateCoachingPlanInput,
        *,
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]:
        req_hash = _canonical_hash(body.model_dump(mode="json"))

        def _op(cur: sqlite3.Cursor) -> tuple[dict[str, Any], bool]:
            existing = self._check_idempotency_cur(
                cur, scope=idempotency_scope, idempotency_key=idempotency_key, req_hash=req_hash
            )
            if existing is not None:
                return existing, True

            plan_id = f"plan_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            cur.execute(
                """
                INSERT INTO coaching_plans (
                    plan_id, revision, agent_id, behavior, status, target_rate, metric_version,
                    baseline_start, baseline_end, follow_up_date, exercise, selection_rules_json,
                    baseline_snapshot_json, last_progress_json, calculation_revision,
                    comparison_stale, stale_reasons_json, created_by, created_at, updated_at
                ) VALUES (?, 1, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 1, 0, '[]', ?, ?, ?)
                """,
                (
                    plan_id,
                    body.agent_id,
                    body.behavior,
                    body.target_rate,
                    body.metric_version,
                    body.baseline_start,
                    body.baseline_end,
                    body.follow_up_date,
                    body.exercise,
                    json.dumps(body.selection_rules.model_dump(mode="json"), ensure_ascii=False),
                    body.created_by,
                    now,
                    now,
                ),
            )
            created = self._load_plan_cur(cur, plan_id)
            assert created is not None
            self._write_idempotency_cur(
                cur,
                scope=idempotency_scope,
                idempotency_key=idempotency_key,
                req_hash=req_hash,
                response=created,
            )
            return created, False

        return self._run_tx(_op)

    def list_plans(self, *, agent_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            if agent_id:
                rows = cur.execute(
                    "SELECT plan_id FROM coaching_plans WHERE agent_id = ? ORDER BY created_at DESC",
                    (agent_id,),
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT plan_id FROM coaching_plans ORDER BY created_at DESC"
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                loaded = self._load_plan_cur(cur, str(r["plan_id"]))
                if loaded is not None:
                    out.append(loaded)
            return out

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._load_plan_cur(self._conn.cursor(), plan_id)

    def record_session(
        self,
        plan_id: str,
        body: CreateCoachingSessionInput,
        *,
        calls: Sequence[dict[str, Any]],
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool] | None:
        req_hash = _canonical_hash({"plan_id": plan_id, **body.model_dump(mode="json")})

        def _op(cur: sqlite3.Cursor) -> tuple[dict[str, Any], bool] | None:
            existing = self._check_idempotency_cur(
                cur, scope=idempotency_scope, idempotency_key=idempotency_key, req_hash=req_hash
            )
            if existing is not None:
                return existing, True

            plan = self._load_plan_cur(cur, plan_id)
            if plan is None:
                return None

            if int(plan["revision"]) != body.expected_revision:
                raise CoachingRevisionConflictError(
                    f"Revision conflict for plan {plan_id}: "
                    f"expected {body.expected_revision}, got {plan['revision']}"
                )

            base_end_dt = parse_aware_timestamp_utc(plan["baseline_end"])
            held_dt = parse_aware_timestamp_utc(body.held_at)
            assert base_end_dt is not None and held_dt is not None
            if held_dt < base_end_dt:
                raise ValueError(
                    "Invalid session chronology: coaching session held_at must be >= baseline_end"
                )

            deleted_rows = cur.execute("SELECT call_id FROM deleted_call_tombstones").fetchall()
            deleted_ids = {str(r["call_id"]) for r in deleted_rows}

            session_id = f"sess_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            cur.execute(
                """
                INSERT INTO coaching_sessions (
                    session_id, plan_id, held_at, agreement, next_step, next_check_in, coach_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    plan_id,
                    body.held_at,
                    body.agreement,
                    body.next_step,
                    body.next_check_in,
                    body.coach_id,
                    now,
                ),
            )

            # Lock baseline_snapshot on the first session if not yet locked.
            snapshot_json = None
            if plan["baseline_snapshot"] is None:
                sess_list = [*plan["sessions"], {"held_at": body.held_at}]
                prog = compute_plan_progress(
                    plan,
                    calls,
                    deleted_call_ids=deleted_ids,
                    sessions=sess_list,
                )
                calls_by_id = {
                    str(c.get("id")): int(c.get("revision") or 1) for c in calls if c.get("id")
                }
                snapshot = {
                    "locked_at": now,
                    "session_id": session_id,
                    "before_numerator": prog["before_numerator"],
                    "before_denominator": prog["before_denominator"],
                    "before_rate": prog["before_rate"],
                    "call_ids": list(prog["before_call_ids"]),
                    "call_revisions": [
                        [cid, calls_by_id.get(cid, 1)] for cid in prog["before_call_ids"]
                    ],
                }
                snapshot_json = json.dumps(snapshot, ensure_ascii=False)
                cur.execute(
                    "UPDATE coaching_plans SET revision = ?, baseline_snapshot_json = ?, updated_at = ? "
                    "WHERE plan_id = ?",
                    (int(plan["revision"]) + 1, snapshot_json, now, plan_id),
                )
            else:
                cur.execute(
                    "UPDATE coaching_plans SET revision = ?, updated_at = ? WHERE plan_id = ?",
                    (int(plan["revision"]) + 1, now, plan_id),
                )

            updated_plan = self._load_plan_cur(cur, plan_id)
            assert updated_plan is not None
            self._write_idempotency_cur(
                cur,
                scope=idempotency_scope,
                idempotency_key=idempotency_key,
                req_hash=req_hash,
                response=updated_plan,
            )
            return updated_plan, False

        return self._run_tx(_op)

    def record_plan_review(
        self,
        plan_id: str,
        body: CreateCoachingPlanReviewInput,
        *,
        idempotency_scope: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool] | None:
        req_hash = _canonical_hash({"plan_id": plan_id, **body.model_dump(mode="json")})

        def _op(cur: sqlite3.Cursor) -> tuple[dict[str, Any], bool] | None:
            existing = self._check_idempotency_cur(
                cur, scope=idempotency_scope, idempotency_key=idempotency_key, req_hash=req_hash
            )
            if existing is not None:
                return existing, True

            plan = self._load_plan_cur(cur, plan_id)
            if plan is None:
                return None

            if int(plan["revision"]) != body.expected_revision:
                raise CoachingRevisionConflictError(
                    f"Revision conflict for plan {plan_id}: "
                    f"expected {body.expected_revision}, got {plan['revision']}"
                )

            next_status = "closed" if body.decision == "close" else "active"
            next_target = (
                body.new_target_rate
                if body.new_target_rate is not None
                else float(plan["target_rate"])
            )
            next_follow = (
                body.new_follow_up_date
                if body.new_follow_up_date is not None
                else str(plan["follow_up_date"])
            )
            next_exercise = (
                body.new_exercise if body.new_exercise is not None else str(plan["exercise"])
            )

            base_end_dt = parse_aware_timestamp_utc(plan["baseline_end"])
            follow_dt = parse_aware_timestamp_utc(next_follow)
            if base_end_dt is not None and follow_dt is not None and follow_dt < base_end_dt:
                raise ValueError("new_follow_up_date cannot precede baseline_end")

            changes = {
                "status": next_status,
                "target_rate": next_target,
                "follow_up_date": next_follow,
                "exercise": next_exercise,
            }
            review_id = f"prev_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            cur.execute(
                """
                INSERT INTO coaching_plan_reviews (
                    review_id, plan_id, expected_revision, decision, rationale, reviewer_id, changes_json, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    plan_id,
                    body.expected_revision,
                    body.decision,
                    body.rationale,
                    body.reviewer_id,
                    json.dumps(changes, ensure_ascii=False),
                    now,
                ),
            )
            cur.execute(
                """
                UPDATE coaching_plans
                SET revision = ?, status = ?, target_rate = ?, follow_up_date = ?, exercise = ?, updated_at = ?
                WHERE plan_id = ?
                """,
                (
                    int(plan["revision"]) + 1,
                    next_status,
                    next_target,
                    next_follow,
                    next_exercise,
                    now,
                    plan_id,
                ),
            )
            updated_plan = self._load_plan_cur(cur, plan_id)
            assert updated_plan is not None
            self._write_idempotency_cur(
                cur,
                scope=idempotency_scope,
                idempotency_key=idempotency_key,
                req_hash=req_hash,
                response=updated_plan,
            )
            return updated_plan, False

        return self._run_tx(_op)

    def purge_call_references(self, call_id: str) -> set[str]:
        """Idempotently record deletion tombstone, strip call refs, and mark plans stale."""

        def _op(cur: sqlite3.Cursor) -> set[str]:
            now = _utc_now()
            rows = cur.execute("SELECT * FROM coaching_plans").fetchall()
            affected: set[str] = set()
            for row in rows:
                pid = str(row["plan_id"])
                snap = (
                    json.loads(str(row["baseline_snapshot_json"]))
                    if row["baseline_snapshot_json"] is not None
                    else None
                )
                last_prog = (
                    json.loads(str(row["last_progress_json"]))
                    if row["last_progress_json"] is not None
                    else None
                )
                refs_call = False
                if isinstance(snap, dict) and call_id in (snap.get("call_ids") or []):
                    refs_call = True
                if isinstance(last_prog, dict):
                    for key in ("before_call_ids", "after_call_ids"):
                        ids = list(last_prog.get(key) or [])
                        if call_id in ids:
                            refs_call = True
                            last_prog[key] = [x for x in ids if x != call_id]
                    for ex_key in ("positive_examples", "development_examples"):
                        exs = list(last_prog.get(ex_key) or [])
                        filtered = [
                            e for e in exs if isinstance(e, dict) and e.get("call_id") != call_id
                        ]
                        if len(filtered) != len(exs):
                            refs_call = True
                            last_prog[ex_key] = filtered
                if refs_call:
                    affected.add(pid)
                    stale_reasons = list(json.loads(str(row["stale_reasons_json"])))
                    if "underlying_call_deleted" not in stale_reasons:
                        stale_reasons.append("underlying_call_deleted")
                    cur.execute(
                        """
                        UPDATE coaching_plans
                        SET last_progress_json = ?,
                            comparison_stale = 1,
                            stale_reasons_json = ?,
                            calculation_revision = calculation_revision + 1,
                            updated_at = ?
                        WHERE plan_id = ?
                        """,
                        (
                            json.dumps(last_prog, ensure_ascii=False)
                            if last_prog is not None
                            else None,
                            json.dumps(stale_reasons, ensure_ascii=False),
                            now,
                            pid,
                        ),
                    )

            existing_tomb = cur.execute(
                "SELECT affected_plan_ids_json FROM deleted_call_tombstones WHERE call_id = ?",
                (call_id,),
            ).fetchone()
            merged_affected = sorted(
                affected
                | (
                    set(json.loads(str(existing_tomb["affected_plan_ids_json"])))
                    if existing_tomb is not None
                    else set()
                )
            )
            cur.execute(
                """
                INSERT INTO deleted_call_tombstones (call_id, deleted_at, affected_plan_ids_json)
                VALUES (?, ?, ?)
                ON CONFLICT(call_id) DO UPDATE SET
                    affected_plan_ids_json = excluded.affected_plan_ids_json
                """,
                (call_id, now, json.dumps(merged_affected, ensure_ascii=False)),
            )
            return set(merged_affected)

        return self._run_tx(_op)

    def mark_agent_plans_stale(
        self, agent_ids: Sequence[str], *, reason: str = "agent_reassigned"
    ) -> list[str]:
        """Mark every plan for the given agents stale (Fas 04 / COACH-07).

        Called when a call's agent assignment changes: before/after
        comparisons for BOTH the previous and the new agent are invalidated
        until a coach re-baselines, so neither person's progress can silently
        inherit the other's calls.
        """
        targets = {str(a) for a in agent_ids if str(a)}
        if not targets:
            return []

        def _op(cur: sqlite3.Cursor) -> list[str]:
            now = _utc_now()
            affected: list[str] = []
            rows = cur.execute(
                "SELECT plan_id, agent_id, stale_reasons_json FROM coaching_plans"
            ).fetchall()
            for row in rows:
                if str(row["agent_id"]) not in targets:
                    continue
                reasons = json.loads(str(row["stale_reasons_json"]) or "[]")
                if reason not in reasons:
                    reasons.append(reason)
                cur.execute(
                    """
                    UPDATE coaching_plans
                    SET comparison_stale = 1, stale_reasons_json = ?, updated_at = ?
                    WHERE plan_id = ?
                    """,
                    (json.dumps(reasons, ensure_ascii=False), now, str(row["plan_id"])),
                )
                affected.append(str(row["plan_id"]))
            return affected

        return self._run_tx(_op)

    def save_progress_snapshot(self, plan_id: str, progress: dict[str, Any]) -> None:
        """Persist latest computed comparison summary (call IDs & metrics only; zero quotes)."""

        def _op(cur: sqlite3.Cursor) -> None:
            cur.execute(
                """
                UPDATE coaching_plans
                SET last_progress_json = ?, comparison_stale = ?, stale_reasons_json = ?
                WHERE plan_id = ?
                """,
                (
                    json.dumps(progress, ensure_ascii=False),
                    1 if progress.get("comparison_stale") else 0,
                    json.dumps(list(progress.get("stale_reasons") or []), ensure_ascii=False),
                    plan_id,
                ),
            )

        self._run_tx(_op)

    def list_deleted_call_ids(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT call_id FROM deleted_call_tombstones").fetchall()
            return {str(r["call_id"]) for r in rows}

    def lookup_idempotency(
        self, *, scope: str, idempotency_key: str, request_payload: Any
    ) -> dict[str, Any] | None:
        req_hash = _canonical_hash(request_payload)
        with self._lock:
            return self._check_idempotency_cur(
                self._conn.cursor(),
                scope=scope,
                idempotency_key=idempotency_key,
                req_hash=req_hash,
            )

    def save_idempotency(
        self, *, scope: str, idempotency_key: str, request_payload: Any, response: dict[str, Any]
    ) -> None:
        req_hash = _canonical_hash(request_payload)

        def _op(cur: sqlite3.Cursor) -> None:
            existing = self._check_idempotency_cur(
                cur, scope=scope, idempotency_key=idempotency_key, req_hash=req_hash
            )
            if existing is None:
                self._write_idempotency_cur(
                    cur,
                    scope=scope,
                    idempotency_key=idempotency_key,
                    req_hash=req_hash,
                    response=response,
                )

        self._run_tx(_op)


__all__ = [
    "CoachingIdempotencyConflictError",
    "CoachingRevisionConflictError",
    "CoachingStorage",
    "SQLiteCoachingStore",
]
