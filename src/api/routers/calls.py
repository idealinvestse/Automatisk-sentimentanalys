"""Server-side call history (analyzed reports)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ...core.call_identity import collect_record_agent_ids
from ..call_persistence import get_call_store, invalidate_agent_caches
from ..call_store import CallStore, RevisionConflictError, new_call_id
from ..operator_actor import resolve_operator_actor
from ..schemas import CallAssignmentRequest
from .coaching import get_coaching_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/calls", tags=["Calls"])


class CallUpsertRequest(BaseModel):
    """Store or update an analyzed call."""

    id: str | None = Field(None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._-]+$")
    transcript: dict[str, Any] = Field(default_factory=dict)
    report: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    customer_id: str | None = None
    status: str | None = None
    occurred_at: str | None = None
    call_type: str | None = None
    agent_id: str | None = None
    assignment_status: str | None = None
    assignment_source: str | None = None
    agent_intervals: list[dict[str, Any]] | None = None


class CallListResponse(BaseModel):
    calls: list[dict[str, Any]]
    count: int


def _store(request: Request) -> CallStore:
    return get_call_store(request)


@router.get("", response_model=CallListResponse)
async def list_calls(
    request: Request,
    limit: int = Query(50, ge=1, le=500),
) -> CallListResponse:
    """List recently saved analyzed calls (newest first)."""
    calls = _store(request).list(limit=limit)
    return CallListResponse(calls=calls, count=len(calls))


@router.get("/{call_id}")
async def get_call(call_id: str, request: Request) -> dict[str, Any]:
    """Fetch a single saved call by id."""
    doc = _store(request).get(call_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return doc


@router.put("/{call_id}")
async def upsert_call(call_id: str, body: CallUpsertRequest, request: Request) -> dict[str, Any]:
    """Create or update a saved call without overwriting server-verified attribution."""
    if body.id is not None and body.id != call_id:
        raise HTTPException(status_code=422, detail="Path id must match body.id")
    try:
        saved = _store(request).save(
            call_id,
            {
                "transcript": body.transcript,
                "report": body.report,
                "meta": body.meta,
                "created_at": body.created_at,
                "customer_id": body.customer_id,
                "status": body.status,
                "occurred_at": body.occurred_at,
                "call_type": body.call_type,
                "agent_id": body.agent_id,
                "assignment_status": body.assignment_status,
                "assignment_source": body.assignment_source,
                "agent_intervals": body.agent_intervals,
            },
            allow_assignment_override=False,
            allow_verified_create=False,
        )
        invalidate_agent_caches(
            getattr(request.app.state, "cache", None),
            collect_record_agent_ids(saved),
        )
        return saved
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("")
async def create_call(body: CallUpsertRequest, request: Request) -> dict[str, Any]:
    """Create or update a saved call without self-verifying agent attribution."""
    call_id = body.id or new_call_id()
    try:
        saved = _store(request).save(
            call_id,
            {
                "transcript": body.transcript,
                "report": body.report,
                "meta": body.meta,
                "created_at": body.created_at,
                "customer_id": body.customer_id,
                "status": body.status or "completed",
                "occurred_at": body.occurred_at,
                "call_type": body.call_type,
                "agent_id": body.agent_id,
                "assignment_status": body.assignment_status,
                "assignment_source": body.assignment_source,
                "agent_intervals": body.agent_intervals,
            },
            allow_assignment_override=False,
            allow_verified_create=False,
        )
        invalidate_agent_caches(
            getattr(request.app.state, "cache", None),
            collect_record_agent_ids(saved),
        )
        return saved
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.patch("/{call_id}/assignment")
async def update_call_assignment(
    call_id: str,
    body: CallAssignmentRequest,
    request: Request,
) -> dict[str, Any]:
    """Server-controlled operator assignment update with optimistic revision locking."""
    store = _store(request)
    before_doc = store.get(call_id)
    before_agents = collect_record_agent_ids(before_doc) if before_doc else set()
    try:
        result = store.update_assignment(
            call_id,
            agent_id=body.agent_id,
            assignment_status=body.assignment_status,
            assignment_source=body.assignment_source,
            agent_intervals=(
                [iv.model_dump() for iv in body.agent_intervals]
                if body.agent_intervals is not None
                else None
            ),
            occurred_at=body.occurred_at,
            update_occurred_at="occurred_at" in body.model_fields_set,
            call_type=body.call_type,
            update_call_type="call_type" in body.model_fields_set,
            assigned_by=resolve_operator_actor(body.assigned_by)[0],
            expected_revision=body.expected_revision,
        )
    except RevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if result is None:
        raise HTTPException(status_code=404, detail="Call not found")
    updated_doc, affected_agents = result
    invalidate_agent_caches(getattr(request.app.state, "cache", None), affected_agents)
    # Fas 04 / COACH-07: an actual agent change invalidates before/after
    # comparisons for BOTH the previous and the new agent.
    after_agents = collect_record_agent_ids(updated_doc)
    if before_agents != after_agents:
        try:
            get_coaching_store(request).mark_agent_plans_stale(
                sorted(before_agents | after_agents), reason="agent_reassigned"
            )
        except Exception:  # pragma: no cover - never fail the assignment itself
            logger.warning("mark_agent_plans_stale failed after reassignment", exc_info=True)
    return updated_doc


@router.delete("/{call_id}")
async def delete_call(call_id: str, request: Request) -> dict[str, Any]:
    """Delete a saved call and every analysis-job artifact for it (AUD-08)."""
    store = _store(request)
    existing = store.get(call_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Call not found")
    affected = collect_record_agent_ids(existing)
    # Fas 04 / COACH-08: durable tombstone FIRST. If the process dies between
    # writes, the call stays invisible (assessment 404, plan progress
    # excludes it) and a delete retry finishes the cascade idempotently —
    # deleted examples/targets can never resurrect from a later snapshot.
    get_coaching_store(request).purge_call_references(call_id)
    manager = getattr(request.app.state, "analysis_jobs", None)
    if manager is not None:
        manager.delete_by_call_id(call_id)
    store.delete(call_id)
    invalidate_agent_caches(getattr(request.app.state, "cache", None), affected)
    return {"id": call_id, "deleted": True}
