"""File-backed store for analyzed call reports (server-side call history)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import re
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..core.assessment_review import (
    AssessmentInvalidationEvent,
    AssessmentRevision,
    build_assessment_revision,
    create_coach_review_event,
    resolve_assessment_state,
)
from ..core.call_identity import (
    ASSIGNMENT_SOURCES,
    ASSIGNMENT_STATUSES,
    VERIFIED_ASSIGNMENT_SOURCES,
    collect_record_agent_ids,
    intervals_have_reliable_boundaries,
    normalize_call_type,
    parse_aware_timestamp_utc,
    validate_agent_id,
    validate_agent_intervals,
)

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def new_call_id() -> str:
    """Issue a server-owned stable call identifier."""
    return uuid.uuid4().hex


def content_fingerprint(payload: Any) -> str:
    """Stable SHA-256 fingerprint of canonical JSON content (AUD-06)."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyConflictError(ValueError):
    """An idempotency key was reused with different content."""


class RevisionConflictError(ValueError):
    """Optimistic concurrency check failed on call revision."""


def call_idempotency_key(
    customer_id: str | None,
    source: str,
    config_fingerprint: str | None,
) -> str | None:
    """Idempotency key: customer + source filename + frozen config fingerprint.

    Returns ``None`` when there is no customer and no source name — otherwise
    every anonymous ``/analyze_pipeline`` call would collide on the same key.
    """
    cid = (customer_id or "").strip().lower()
    name = Path(source or "").name.strip()
    if not cid and not name:
        return None
    raw = f"{cid or '-'}|{name or '-'}|{(config_fingerprint or '-').strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _resolve_initial_or_unverified_assignment(
    *,
    raw_agent_id: Any,
    raw_status: Any,
    raw_source: Any,
    raw_intervals: Any,
    raw_assigned_by: Any,
    allow_verified: bool,
    fallback_assigned_at: str | None,
) -> dict[str, Any]:
    agent_id = validate_agent_id(raw_agent_id)
    intervals = validate_agent_intervals(raw_intervals)
    distinct_interval_agents = {iv["agent_id"] for iv in intervals}

    if len(distinct_interval_agents) == 1 and agent_id is None:
        agent_id = next(iter(distinct_interval_agents))
    elif (
        len(distinct_interval_agents) == 1
        and agent_id is not None
        and agent_id not in distinct_interval_agents
    ):
        raise ValueError("Top-level agent_id conflicts with agent_intervals")
    elif len(distinct_interval_agents) > 1:
        agent_id = None

    has_identity = agent_id is not None or bool(intervals)
    req_status = str(raw_status) if raw_status is not None else None
    req_source = str(raw_source) if raw_source is not None else None
    if req_status is not None and req_status not in ASSIGNMENT_STATUSES:
        raise ValueError(f"Unsupported assignment_status: {req_status!r}")
    if req_source is not None and req_source not in ASSIGNMENT_SOURCES:
        raise ValueError(f"Unsupported assignment_source: {req_source!r}")

    if not has_identity:
        if req_status == "verified":
            raise ValueError("Verified assignment requires agent_id or agent_intervals")
        return {
            "agent_id": None,
            "assignment_status": "unknown",
            "assignment_source": "none",
            "agent_intervals": [],
            "assigned_by": None,
            "assigned_at": None,
        }

    if len(distinct_interval_agents) > 1:
        reliable = intervals_have_reliable_boundaries(intervals)
        if not allow_verified:
            intervals = [
                {**iv, "assignment_status": "unverified", "assignment_source": "unverified_hint"}
                for iv in intervals
            ]
        if not reliable:
            status = "multi_agent_ambiguous"
        elif allow_verified and all(iv["assignment_status"] == "verified" for iv in intervals):
            status = "verified"
        else:
            status = "unverified"
        source = (
            req_source
            if allow_verified and req_source in VERIFIED_ASSIGNMENT_SOURCES
            else "unverified_hint"
        )
        return {
            "agent_id": None,
            "assignment_status": status,
            "assignment_source": source,
            "agent_intervals": intervals,
            "assigned_by": (
                str(raw_assigned_by).strip()
                if isinstance(raw_assigned_by, str) and raw_assigned_by.strip()
                else None
            ),
            "assigned_at": fallback_assigned_at or _utc_now(),
        }

    # Single-agent attribution
    if allow_verified and req_status == "verified":
        source = req_source or "operator_manual"
        if source not in VERIFIED_ASSIGNMENT_SOURCES:
            raise ValueError(f"Verified assignment requires a verified source, got {source!r}")
        if intervals:
            intervals = [
                {**iv, "assignment_status": "verified", "assignment_source": source}
                for iv in intervals
            ]
        return {
            "agent_id": agent_id,
            "assignment_status": "verified",
            "assignment_source": source,
            "agent_intervals": intervals,
            "assigned_by": (
                str(raw_assigned_by).strip()
                if isinstance(raw_assigned_by, str) and raw_assigned_by.strip()
                else "operator"
            ),
            "assigned_at": fallback_assigned_at or _utc_now(),
        }

    # Generic PUT/POST or hinted intake without explicit verification is always capped to unverified.
    if intervals:
        intervals = [
            {**iv, "assignment_status": "unverified", "assignment_source": "unverified_hint"}
            for iv in intervals
        ]
    return {
        "agent_id": agent_id,
        "assignment_status": "unverified",
        "assignment_source": "unverified_hint",
        "agent_intervals": intervals,
        "assigned_by": (
            str(raw_assigned_by).strip()
            if isinstance(raw_assigned_by, str) and raw_assigned_by.strip()
            else None
        ),
        "assigned_at": fallback_assigned_at or _utc_now(),
    }


class CallStore:
    """Persist call analysis artifacts as JSON under ``{state_dir}/calls/``."""

    def __init__(self, state_dir: str | Path) -> None:
        self._root = Path(state_dir) / "calls"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, call_id: str) -> Path:
        if not _SAFE_ID.match(call_id):
            raise ValueError(f"Invalid call id: {call_id!r}")
        return self._root / f"{call_id}.json"

    @staticmethod
    def _read_unlocked(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read call %s: %s", path.stem, exc)
            return None

    @staticmethod
    def _atomic_write_unlocked(path: Path, doc: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise

    def save(
        self,
        call_id: str,
        payload: dict[str, Any],
        *,
        allow_assignment_override: bool = False,
        allow_verified_create: bool = False,
    ) -> dict[str, Any]:
        """Upsert a call record with server-controlled assignment and revision tracking."""
        path = self._path(call_id)
        with self._lock:
            existing = self._read_unlocked(path)
            created_at = (
                payload.get("created_at") or (existing or {}).get("created_at") or _utc_now()
            )
            existing_meta = dict((existing or {}).get("meta") or {})
            incoming_meta = payload.get("meta")
            meta = (
                {**existing_meta, **incoming_meta} if incoming_meta is not None else existing_meta
            )
            existing_prov = dict((existing or {}).get("provenance") or {})
            incoming_prov = payload.get("provenance")
            provenance = (
                {**existing_prov, **incoming_prov} if incoming_prov is not None else existing_prov
            )
            existing_status = (existing or {}).get("status")
            incoming_status = payload.get("status")
            # AUD-10/11 lifecycle guard: a late "transcribed" write (persisted
            # after queue admission) must never downgrade a finished call.
            if incoming_status == "transcribed" and existing_status in {
                "completed",
                "completed_degraded",
                "failed",
            }:
                incoming_status = existing_status
                if payload.get("report") is None:
                    payload = {**payload, "report": (existing or {}).get("report")}

            # Validate occurred_at & call_type when supplied, but never overwrite
            # server-established occurrence timestamps/call_type via generic updates.
            raw_occ = payload.get("occurred_at")
            parsed_occ = parse_aware_timestamp_utc(raw_occ) if raw_occ is not None else None
            existing_occ = (existing or {}).get("occurred_at")
            if existing is not None and existing_occ is not None and not allow_assignment_override:
                occurred_at = existing_occ
            elif parsed_occ is not None:
                occurred_at = parsed_occ.isoformat()
            else:
                occurred_at = existing_occ if existing is not None else None

            raw_call_type = payload.get("call_type")
            normalized_type = normalize_call_type(raw_call_type)
            existing_type = (existing or {}).get("call_type")
            if existing is not None and existing_type is not None and not allow_assignment_override:
                call_type = existing_type
            else:
                call_type = normalized_type if normalized_type is not None else existing_type

            # Preserve server-verified/ambiguous assignment on generic upserts and reanalysis.
            existing_assign_status = str((existing or {}).get("assignment_status") or "unknown")
            incoming_has_assignment = payload.get("agent_id") is not None or bool(
                payload.get("agent_intervals")
            )
            if (
                existing is not None
                and not allow_assignment_override
                and (
                    existing_assign_status in {"verified", "multi_agent_ambiguous"}
                    or not incoming_has_assignment
                )
            ):
                assignment = {
                    "agent_id": existing.get("agent_id"),
                    "assignment_status": existing_assign_status,
                    "assignment_source": existing.get("assignment_source") or "none",
                    "agent_intervals": list(existing.get("agent_intervals") or []),
                    "assigned_by": existing.get("assigned_by"),
                    "assigned_at": existing.get("assigned_at"),
                }
            else:
                assignment = _resolve_initial_or_unverified_assignment(
                    raw_agent_id=payload.get("agent_id"),
                    raw_status=payload.get("assignment_status"),
                    raw_source=payload.get("assignment_source"),
                    raw_intervals=payload.get("agent_intervals"),
                    raw_assigned_by=payload.get("assigned_by"),
                    allow_verified=allow_verified_create or allow_assignment_override,
                    fallback_assigned_at=(existing or {}).get("assigned_at"),
                )

            revision = 1 if existing is None else int(existing.get("revision") or 1) + 1
            existing_asm_revs = list((existing or {}).get("assessment_revisions") or [])
            existing_reviews = list((existing or {}).get("coach_reviews") or [])
            existing_invalidations = list((existing or {}).get("assessment_invalidations") or [])

            final_report = (
                payload.get("report")
                if payload.get("report") is not None
                else (existing or {}).get("report") or {}
            )
            if payload.get("report") is not None and isinstance(final_report, dict):
                results_dict = final_report.get("results") or {}
                qa_dict = (
                    results_dict.get("qa") or results_dict.get("compliance_qa")
                    if isinstance(results_dict, dict)
                    else None
                )
                if isinstance(qa_dict, dict) and (
                    qa_dict.get("scorecard_name") or qa_dict.get("criteria_results")
                ):
                    raw_llm = results_dict.get("llm") if isinstance(results_dict, dict) else None
                    raw_llm_meta = raw_llm.get("meta") if isinstance(raw_llm, dict) else None
                    llm_meta: dict[str, Any] = (
                        raw_llm_meta if isinstance(raw_llm_meta, dict) else {}
                    )
                    raw_rep_meta = final_report.get("meta")
                    report_meta: dict[str, Any] = (
                        raw_rep_meta if isinstance(raw_rep_meta, dict) else {}
                    )
                    model_id = (
                        llm_meta.get("model")
                        or (meta or {}).get("llm_model")
                        or report_meta.get("llm_model")
                    )
                    prompt_ver = (
                        llm_meta.get("prompt_version")
                        or report_meta.get("prompt_version")
                        or qa_dict.get("assessment_method_version")
                    )
                    asm_rev = build_assessment_revision(
                        call_id=call_id,
                        report_revision=revision,
                        qa_result=qa_dict,
                        model_id=str(model_id) if model_id else None,
                        prompt_version=str(prompt_ver) if prompt_ver else None,
                    )
                    existing_asm_revs.append(asm_rev.model_dump(mode="json"))

            doc = {
                "id": call_id,
                "revision": revision,
                "created_at": created_at,
                "updated_at": _utc_now(),
                "occurred_at": occurred_at,
                "call_type": call_type,
                "customer_id": payload.get("customer_id")
                if payload.get("customer_id") is not None
                else (existing or {}).get("customer_id"),
                "agent_id": assignment["agent_id"],
                "assignment_status": assignment["assignment_status"],
                "assignment_source": assignment["assignment_source"],
                "agent_intervals": assignment["agent_intervals"],
                "assigned_by": assignment["assigned_by"],
                "assigned_at": assignment["assigned_at"],
                "status": incoming_status or existing_status or "completed",
                "input_fingerprint": payload.get("input_fingerprint")
                or (existing or {}).get("input_fingerprint"),
                "idempotency_key": payload.get("idempotency_key")
                or (existing or {}).get("idempotency_key"),
                "transcript": payload.get("transcript")
                if payload.get("transcript") is not None
                else (existing or {}).get("transcript") or {},
                "report": final_report,
                "meta": meta,
                "provenance": provenance,
                "assessment_revisions": existing_asm_revs,
                "coach_reviews": existing_reviews,
                "assessment_invalidations": existing_invalidations,
            }
            self._atomic_write_unlocked(path, doc)
            return doc

    def update_assignment(
        self,
        call_id: str,
        *,
        agent_id: str | None = None,
        assignment_status: str = "verified",
        assignment_source: str = "operator_manual",
        agent_intervals: Sequence[dict[str, Any]] | None = None,
        occurred_at: str | None = None,
        update_occurred_at: bool = False,
        call_type: str | None = None,
        update_call_type: bool = False,
        assigned_by: str = "operator",
        expected_revision: int | None = None,
    ) -> tuple[dict[str, Any], set[str]] | None:
        """Apply a server-controlled operator assignment/time/type update with revision check."""
        path = self._path(call_id)
        with self._lock:
            existing = self._read_unlocked(path)
            if existing is None:
                return None

            current_rev = int(existing.get("revision") or 1)
            if expected_revision is not None and current_rev != expected_revision:
                raise RevisionConflictError(
                    f"Revision conflict for call {call_id}: expected {expected_revision}, got {current_rev}"
                )

            if assignment_status not in ASSIGNMENT_STATUSES:
                raise ValueError(f"Unsupported assignment_status: {assignment_status!r}")
            if assignment_source not in ASSIGNMENT_SOURCES:
                raise ValueError(f"Unsupported assignment_source: {assignment_source!r}")

            cleaned_by = (assigned_by or "").strip()
            if not cleaned_by:
                raise ValueError("assigned_by must not be empty")

            resolved_agent = validate_agent_id(agent_id)
            intervals = validate_agent_intervals(agent_intervals)
            distinct_agents = {iv["agent_id"] for iv in intervals}

            if len(distinct_agents) == 1:
                only_agent = next(iter(distinct_agents))
                if resolved_agent is not None and resolved_agent != only_agent:
                    raise ValueError("Top-level agent_id conflicts with agent_intervals")
                resolved_agent = only_agent
            elif len(distinct_agents) > 1:
                resolved_agent = None

            final_status = assignment_status
            final_source = assignment_source
            if final_status == "unknown":
                if resolved_agent is not None or intervals:
                    raise ValueError(
                        "assignment_status='unknown' cannot carry agent_id or agent_intervals"
                    )
                final_source = "none"
            elif final_status in {"verified", "unverified"}:
                if resolved_agent is None and not intervals:
                    raise ValueError(
                        f"assignment_status={final_status!r} requires agent_id or agent_intervals"
                    )
                if final_status == "verified" and final_source not in VERIFIED_ASSIGNMENT_SOURCES:
                    raise ValueError(
                        f"Verified assignment requires a verified assignment_source, got {final_source!r}"
                    )

            if len(distinct_agents) > 1 and not intervals_have_reliable_boundaries(intervals):
                final_status = "multi_agent_ambiguous"

            # Verify operator/coach identity is distinct from attributed agent(s) and customer_id.
            cust_id = existing.get("customer_id")
            if (
                isinstance(cust_id, str)
                and cust_id.strip()
                and cleaned_by.lower() == cust_id.strip().lower()
            ):
                raise ValueError("assigned_by must be distinct from customer_id")
            if resolved_agent is not None and cleaned_by.lower() == resolved_agent.lower():
                raise ValueError(
                    "assigned_by must identify an operator/coach distinct from agent_id"
                )
            if any(cleaned_by.lower() == a.lower() for a in distinct_agents):
                raise ValueError(
                    "assigned_by must identify an operator/coach distinct from interval agents"
                )

            next_occ = existing.get("occurred_at")
            if update_occurred_at:
                parsed = parse_aware_timestamp_utc(occurred_at) if occurred_at is not None else None
                next_occ = parsed.isoformat() if parsed is not None else None

            next_call_type = existing.get("call_type")
            if update_call_type:
                next_call_type = normalize_call_type(call_type)

            old_agents = collect_record_agent_ids(existing)
            updated = {
                **existing,
                "revision": current_rev + 1,
                "updated_at": _utc_now(),
                "occurred_at": next_occ,
                "call_type": next_call_type,
                "agent_id": resolved_agent,
                "assignment_status": final_status,
                "assignment_source": final_source,
                "agent_intervals": intervals,
                "assigned_by": cleaned_by,
                "assigned_at": _utc_now(),
            }
            self._atomic_write_unlocked(path, updated)
            affected = old_agents | collect_record_agent_ids(updated)
            return updated, affected

    def record_coach_review(
        self,
        call_id: str,
        *,
        expected_revision: int,
        assessment_id: str,
        target_type: Literal["criterion", "critical_obligation", "overall"],
        target_id: str,
        action: Literal["accept", "modify", "reject"],
        new_decision: str,
        reason: str,
        reviewer_id: str,
        evidence_refs: Sequence[dict[str, Any]] | None = None,
        actor_source: str = "client_declared",
    ) -> dict[str, Any] | None:
        """Append a coach review overlay anchored to the current immutable AssessmentRevision."""
        path = self._path(call_id)
        with self._lock:
            existing = self._read_unlocked(path)
            if existing is None:
                return None

            current_rev = int(existing.get("revision") or 1)
            if expected_revision != current_rev:
                raise RevisionConflictError(
                    f"Revision conflict for call {call_id}: expected {expected_revision}, got {current_rev}"
                )

            revs = list(existing.get("assessment_revisions") or [])
            if not revs:
                raise ValueError(f"Call {call_id} has no immutable assessment revision to review")
            latest_rev = AssessmentRevision.model_validate(revs[-1])
            if latest_rev.assessment_id != assessment_id:
                raise RevisionConflictError(
                    f"Assessment conflict for call {call_id}: expected latest {latest_rev.assessment_id}, got {assessment_id}"
                )

            event = create_coach_review_event(
                revision=latest_rev,
                target_type=target_type,
                target_id=target_id,
                action=action,
                new_decision=new_decision,
                reason=reason,
                reviewer_id=reviewer_id,
                actor_source=actor_source,  # type: ignore[arg-type]
                evidence_refs=evidence_refs,
            )
            reviews = [*list(existing.get("coach_reviews") or []), event.model_dump(mode="json")]
            updated = {
                **existing,
                "revision": current_rev + 1,
                "updated_at": _utc_now(),
                "coach_reviews": reviews,
            }
            self._atomic_write_unlocked(path, updated)
            return {
                "record": updated,
                "review": event.model_dump(mode="json"),
                "assessment_state": resolve_assessment_state(revs, reviews),
            }

    def get_assessment_state(self, call_id: str) -> dict[str, Any] | None:
        """Return resolved current revision, active overlays, and stale/invalidated state."""
        doc = self.get(call_id)
        if doc is None:
            return None
        return resolve_assessment_state(
            list(doc.get("assessment_revisions") or []),
            list(doc.get("coach_reviews") or []),
            list(doc.get("assessment_invalidations") or []),
        )

    def invalidate_assessments(
        self,
        *,
        reason: str,
        invalidated_by: str = "operator",
        assessment_method_versions: Sequence[str] = ("qa_coaching_support_v2",),
        target_call_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Append immutable invalidation markers without deleting prior assessment revisions."""
        target_methods = {
            str(ver).strip() for ver in assessment_method_versions if str(ver).strip()
        }
        now = _utc_now()
        affected_calls: list[str] = []
        invalidated_ids: list[str] = []

        with self._lock:
            paths = (
                [self._path(cid) for cid in target_call_ids]
                if target_call_ids is not None
                else sorted(self._root.glob("*.json"))
            )
            for path in paths:
                existing = self._read_unlocked(path)
                if existing is None:
                    continue
                cid = str(existing.get("id") or path.stem)
                revs = list(existing.get("assessment_revisions") or [])
                invs = list(existing.get("assessment_invalidations") or [])
                already_inv = {
                    str(inv.get("assessment_id")) for inv in invs if isinstance(inv, dict)
                }
                new_events: list[dict[str, Any]] = []
                for rev in revs:
                    if not isinstance(rev, dict):
                        continue
                    asm_id = str(rev.get("assessment_id") or "")
                    method_ver = str(rev.get("assessment_method_version") or "")
                    if asm_id and method_ver in target_methods and asm_id not in already_inv:
                        event = AssessmentInvalidationEvent(
                            invalidation_id=f"inv_{uuid.uuid4().hex[:12]}",
                            assessment_id=asm_id,
                            call_id=cid,
                            reason=reason,
                            invalidated_by=invalidated_by,
                            invalidated_at=now,
                        )
                        new_events.append(event.model_dump(mode="json"))
                        already_inv.add(asm_id)
                        invalidated_ids.append(asm_id)

                if not new_events:
                    continue

                updated = copy.deepcopy(existing)
                updated_invs = [*invs, *new_events]
                updated["assessment_invalidations"] = updated_invs
                fallback_available = any(
                    isinstance(r, dict) and str(r.get("assessment_id") or "") not in already_inv
                    for r in revs
                )
                report_obj = updated.get("report")
                if not isinstance(report_obj, dict):
                    report_obj = {}
                    updated["report"] = report_obj
                results_obj = report_obj.get("results")
                if not isinstance(results_obj, dict):
                    results_obj = {}
                    report_obj["results"] = results_obj
                results_obj["coaching_v2_rollback"] = {
                    "invalidated": True,
                    "reason": reason,
                    "invalidated_by": invalidated_by,
                    "invalidated_at": now,
                    "fallback_available": fallback_available,
                }
                updated["revision"] = int(existing.get("revision") or 1) + 1
                updated["updated_at"] = now
                self._atomic_write_unlocked(path, updated)
                affected_calls.append(cid)

        return {
            "affected_calls": affected_calls,
            "invalidated_assessment_ids": invalidated_ids,
        }

    def get(self, call_id: str) -> dict[str, Any] | None:
        path = self._path(call_id)
        with self._lock:
            return self._read_unlocked(path)

    def iter_all(self) -> list[dict[str, Any]]:
        """Read every persisted call record without UI list truncation limits."""
        docs: list[dict[str, Any]] = []
        with self._lock:
            for path in self._root.glob("*.json"):
                loaded = self._read_unlocked(path)
                if loaded is not None:
                    docs.append(loaded)
        return docs

    def list(self, *, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        items: list[tuple[float, dict[str, Any]]] = []
        with self._lock:
            for path in self._root.glob("*.json"):
                doc = self._read_unlocked(path)
                if doc is None:
                    continue
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                items.append((mtime, doc))
        items.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in items[:limit]]

    def find_all_by_idempotency(self, key: str | None) -> Sequence[dict[str, Any]]:
        """Return every stored call carrying an idempotency key (AUD-06)."""
        if not key:
            return []
        out: list[dict[str, Any]] = []
        with self._lock:
            for path in self._root.glob("*.json"):
                loaded = self._read_unlocked(path)
                if loaded is not None and loaded.get("idempotency_key") == key:
                    out.append(loaded)
        return out

    def find_by_idempotency(self, key: str | None) -> dict[str, Any] | None:
        """Return the stored call matching an idempotency key.

        Scans every record. ``list(limit=500)`` is a UI window and must not
        hide older keys.
        """
        if not key:
            return None
        with self._lock:
            for path in self._root.glob("*.json"):
                loaded = self._read_unlocked(path)
                if loaded is not None and loaded.get("idempotency_key") == key:
                    return loaded
        return None

    def delete(self, call_id: str) -> bool:
        path = self._path(call_id)
        with self._lock:
            if not path.is_file():
                return False
            path.unlink()
            return True
