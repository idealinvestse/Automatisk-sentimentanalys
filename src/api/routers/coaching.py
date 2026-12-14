"""Coaching assessment overlay and longitudinal development plan endpoints (PR 09)."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...core.assessment_review import AssessmentRevision
from ...core.coaching_plans import (
    CreateCoachingPlanInput,
    CreateCoachingPlanReviewInput,
    CreateCoachingSessionInput,
    compute_plan_progress,
)
from ...core.coaching_store import (
    CoachingIdempotencyConflictError,
    CoachingRevisionConflictError,
    SQLiteCoachingStore,
)
from ..call_persistence import get_call_store
from ..call_store import CallStore, RevisionConflictError
from ..operator_actor import resolve_operator_actor

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Coaching"])


def get_coaching_store(request: Request) -> SQLiteCoachingStore:
    """Return initialized SQLiteCoachingStore aligned with active CallStore state dir."""
    call_store = get_call_store(request)
    store = getattr(request.app.state, "coaching_store", None)
    target_dir = call_store._root.parent
    if not isinstance(store, SQLiteCoachingStore) or store._dir.parent != target_dir:
        store = SQLiteCoachingStore(target_dir)
        request.app.state.coaching_store = store
    return store


def _require_idempotency_key(raw_key: str) -> str:
    cleaned = (raw_key or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Idempotency-Key header must not be empty")
    return cleaned


class AssessmentReviewRequest(BaseModel):
    """Request body for `POST /assessments/{assessment_id}/reviews`."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(..., ge=1)
    target_type: Literal["criterion", "critical_obligation", "overall"]
    target_id: str
    action: Literal["accept", "modify", "reject"]
    new_decision: str
    reason: str
    reviewer_id: str = "coach"
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("target_id", "new_decision", "reason", "reviewer_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Review field must not be empty")
        return cleaned


class CallAssessmentResponse(BaseModel):
    """Versioned QA assessment with separated human coach review overlays."""

    call_id: str
    call_revision: int
    source: dict[str, Any]
    coverage: float | None = None
    status: str
    critical_status: str
    approval_blocked: bool = False
    approval_block_reasons: list[str] = Field(default_factory=list)
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)
    current_revision: dict[str, Any]
    revisions: list[dict[str, Any]]
    active_reviews: list[dict[str, Any]]
    stale_reviews: list[dict[str, Any]]
    has_stale_reviews: bool
    effective_decisions: dict[str, dict[str, Any]]
    current_revision_invalidated: bool = False
    invalidations: list[dict[str, Any]] = Field(default_factory=list)
    fallback_revision: dict[str, Any] | None = None
    readable_revision: dict[str, Any] | None = None


class AssessmentReviewResponse(BaseModel):
    """Response from `POST /assessments/{assessment_id}/reviews`."""

    call_id: str
    call_revision: int
    review: dict[str, Any]
    assessment_state: dict[str, Any]
    idempotent_replay: bool = False


class CoachingPlanListResponse(BaseModel):
    plans: list[dict[str, Any]]
    count: int


class CoachingPlanResponse(BaseModel):
    plan: dict[str, Any]
    idempotent_replay: bool = False


class CoachingPlanProgressResponse(BaseModel):
    plan: dict[str, Any]
    progress: dict[str, Any]


def _collect_assessment_evidence_refs(revision: dict[str, Any]) -> list[dict[str, Any]]:
    snapshot = revision.get("qa_snapshot")
    if not isinstance(snapshot, dict):
        return []
    refs: list[dict[str, Any]] = []
    for crit in snapshot.get("criteria_results") or []:
        if not isinstance(crit, dict):
            continue
        cid = str(crit.get("id") or "")
        for sp in crit.get("evidence_spans") or []:
            if isinstance(sp, dict):
                refs.append({"source": "criterion", "id": cid, **sp})
    for co in snapshot.get("critical_obligations") or []:
        if not isinstance(co, dict):
            continue
        coid = str(co.get("id") or "")
        for sp in co.get("evidence_spans") or []:
            if isinstance(sp, dict):
                refs.append({"source": "critical_obligation", "id": coid, **sp})
    return refs


def _find_call_by_assessment_id(store: CallStore, assessment_id: str) -> dict[str, Any] | None:
    for doc in store.iter_all():
        for rev in doc.get("assessment_revisions") or []:
            if isinstance(rev, dict) and rev.get("assessment_id") == assessment_id:
                return doc
    return None


@router.get("/calls/{call_id}/assessment", response_model=CallAssessmentResponse)
async def get_call_assessment(call_id: str, request: Request) -> CallAssessmentResponse:
    """Return versioned QA assessment, evidence anchors, and review overlay state."""
    # Fas 04 / COACH-08: a tombstoned call stays invisible even if the
    # crash-interrupted delete sequence has not removed the call file yet.
    if call_id in get_coaching_store(request).list_deleted_call_ids():
        raise HTTPException(status_code=404, detail="Call not found")
    store = get_call_store(request)
    doc = store.get(call_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Call not found")

    state = store.get_assessment_state(call_id)
    if state is None or state.get("current_revision") is None:
        raise HTTPException(status_code=404, detail="No QA assessment recorded for call")

    cur = state["current_revision"]
    cur_invalidated = bool(state.get("current_revision_invalidated"))
    fallback_rev = state.get("fallback_revision")
    readable = state.get("readable_revision") or cur
    return CallAssessmentResponse(
        call_id=call_id,
        call_revision=int(doc.get("revision") or 1),
        source={
            "scorecard_name": readable.get("scorecard_name"),
            "scorecard_version": readable.get("scorecard_version"),
            "assessment_method_version": readable.get("assessment_method_version"),
            "model_id": readable.get("model_id"),
            "prompt_version": readable.get("prompt_version"),
        },
        coverage=readable.get("coverage"),
        status=str(readable.get("status") or "not_evaluable"),
        critical_status=str(readable.get("critical_status") or "not_applicable"),
        approval_blocked=bool(readable.get("approval_blocked", False)),
        approval_block_reasons=list(readable.get("approval_block_reasons") or []),
        evidence_refs=_collect_assessment_evidence_refs(readable),
        current_revision=cur,
        revisions=list(state.get("revisions") or []),
        active_reviews=list(state.get("active_reviews") or []),
        stale_reviews=list(state.get("stale_reviews") or []),
        has_stale_reviews=bool(state.get("has_stale_reviews")),
        effective_decisions=dict(state.get("effective_decisions") or {}),
        current_revision_invalidated=cur_invalidated,
        invalidations=list(state.get("invalidations") or []),
        fallback_revision=fallback_rev,
        readable_revision=readable,
    )


@router.post("/assessments/{assessment_id}/reviews", response_model=AssessmentReviewResponse)
async def create_assessment_review(
    assessment_id: str,
    body: AssessmentReviewRequest,
    request: Request,
    idempotency_key: Annotated[str, Header(..., alias="Idempotency-Key")],
) -> AssessmentReviewResponse:
    """Accept, modify, or reject an assessment decision with idempotency & revision check."""
    idem_key = _require_idempotency_key(idempotency_key)
    # Fas 04 / COACH-03: actor is server-derived when SENTIMENT_OPERATOR_ID
    # is configured; the body value can never impersonate the operator.
    actor_id, actor_source = resolve_operator_actor(body.reviewer_id)
    body = body.model_copy(update={"reviewer_id": actor_id})
    scope = f"assessment_review:{assessment_id}"
    req_payload = {
        "assessment_id": assessment_id,
        **body.model_dump(mode="json"),
        "actor_source": actor_source,
    }

    coaching_store = get_coaching_store(request)
    try:
        replayed = coaching_store.lookup_idempotency(
            scope=scope, idempotency_key=idem_key, request_payload=req_payload
        )
    except CoachingIdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if replayed is not None:
        return AssessmentReviewResponse(**replayed, idempotent_replay=True)

    call_store = get_call_store(request)
    doc = _find_call_by_assessment_id(call_store, assessment_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Assessment not found")

    call_id = str(doc["id"])
    # Self-review block: the assessed agent can never review own assessment.
    if actor_id == str(doc.get("agent_id") or "") and actor_id:
        raise HTTPException(status_code=422, detail="An agent cannot review their own assessment")
    revs = list(doc.get("assessment_revisions") or [])
    if revs:
        latest = AssessmentRevision.model_validate(revs[-1])
        if latest.assessment_id != assessment_id:
            raise HTTPException(
                status_code=409,
                detail=f"Assessment {assessment_id} superseded by latest {latest.assessment_id}",
            )

    try:
        result = call_store.record_coach_review(
            call_id,
            expected_revision=body.expected_revision,
            assessment_id=assessment_id,
            target_type=body.target_type,
            target_id=body.target_id,
            action=body.action,
            new_decision=body.new_decision,
            reason=body.reason,
            reviewer_id=actor_id,
            evidence_refs=body.evidence_refs,
            actor_source=actor_source,
        )
    except RevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if result is None:
        raise HTTPException(status_code=404, detail="Call not found")

    payload = {
        "call_id": call_id,
        "call_revision": int(result["record"]["revision"]),
        "review": result["review"],
        "assessment_state": result["assessment_state"],
    }
    try:
        coaching_store.save_idempotency(
            scope=scope,
            idempotency_key=idem_key,
            request_payload=req_payload,
            response=payload,
        )
    except CoachingIdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return AssessmentReviewResponse(**payload, idempotent_replay=False)


@router.get("/coaching/plans", response_model=CoachingPlanListResponse)
async def list_coaching_plans(
    request: Request,
    agent_id: str | None = Query(None),
) -> CoachingPlanListResponse:
    """List persisted coaching development plans."""
    store = get_coaching_store(request)
    plans = store.list_plans(agent_id=agent_id)
    return CoachingPlanListResponse(plans=plans, count=len(plans))


@router.post("/coaching/plans", response_model=CoachingPlanResponse)
async def create_coaching_plan(
    body: CreateCoachingPlanInput,
    request: Request,
    idempotency_key: Annotated[str, Header(..., alias="Idempotency-Key")],
) -> CoachingPlanResponse:
    """Create a coaching development plan with explicit selection rules and chronology."""
    idem_key = _require_idempotency_key(idempotency_key)
    actor_id, _src = resolve_operator_actor(body.created_by)  # Fas 04 / COACH-03
    if actor_id == body.agent_id:
        raise HTTPException(
            status_code=422, detail="An agent cannot create their own coaching plan"
        )
    body = body.model_copy(update={"created_by": actor_id})
    store = get_coaching_store(request)
    try:
        plan, replayed = store.create_plan(
            body, idempotency_scope="coaching_plan_create", idempotency_key=idem_key
        )
    except CoachingIdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return CoachingPlanResponse(plan=plan, idempotent_replay=replayed)


@router.post("/coaching/plans/{plan_id}/sessions", response_model=CoachingPlanResponse)
async def create_coaching_session(
    plan_id: str,
    body: CreateCoachingSessionInput,
    request: Request,
    idempotency_key: Annotated[str, Header(..., alias="Idempotency-Key")],
) -> CoachingPlanResponse:
    """Record a coaching session and lock baseline_snapshot on the first session."""
    idem_key = _require_idempotency_key(idempotency_key)
    actor_id, _src = resolve_operator_actor(body.coach_id)  # Fas 04 / COACH-03
    body = body.model_copy(update={"coach_id": actor_id})
    coaching_store = get_coaching_store(request)
    _existing_plan = coaching_store.get_plan(plan_id)
    if _existing_plan is not None and actor_id == str(_existing_plan.get("agent_id") or ""):
        raise HTTPException(
            status_code=422, detail="An agent cannot record a coaching session for themselves"
        )
    call_store = get_call_store(request)
    try:
        res = coaching_store.record_session(
            plan_id,
            body,
            calls=call_store.iter_all(),
            idempotency_scope=f"coaching_session:{plan_id}",
            idempotency_key=idem_key,
        )
    except (CoachingIdempotencyConflictError, CoachingRevisionConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if res is None:
        raise HTTPException(status_code=404, detail="Coaching plan not found")
    plan, replayed = res
    return CoachingPlanResponse(plan=plan, idempotent_replay=replayed)


@router.get("/coaching/plans/{plan_id}/progress", response_model=CoachingPlanProgressResponse)
async def get_coaching_plan_progress(
    plan_id: str,
    request: Request,
) -> CoachingPlanProgressResponse:
    """Compute before/after coaching progress, exclusions, staleness, and example links."""
    coaching_store = get_coaching_store(request)
    plan = coaching_store.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="Coaching plan not found")

    call_store = get_call_store(request)
    deleted_ids = coaching_store.list_deleted_call_ids()
    progress = compute_plan_progress(
        plan,
        call_store.iter_all(),
        deleted_call_ids=deleted_ids,
        sessions=list(plan.get("sessions") or []),
    )
    coaching_store.save_progress_snapshot(plan_id, progress)
    refreshed = coaching_store.get_plan(plan_id) or plan
    return CoachingPlanProgressResponse(plan=refreshed, progress=progress)


@router.post("/coaching/plans/{plan_id}/reviews", response_model=CoachingPlanResponse)
async def review_coaching_plan(
    plan_id: str,
    body: CreateCoachingPlanReviewInput,
    request: Request,
    idempotency_key: Annotated[str, Header(..., alias="Idempotency-Key")],
) -> CoachingPlanResponse:
    """Record a follow-up plan review decision (`continue` | `modify` | `close`)."""
    idem_key = _require_idempotency_key(idempotency_key)
    actor_id, _src = resolve_operator_actor(body.reviewer_id)  # Fas 04 / COACH-03
    body = body.model_copy(update={"reviewer_id": actor_id})
    coaching_store = get_coaching_store(request)
    _existing_plan = coaching_store.get_plan(plan_id)
    if _existing_plan is not None and actor_id == str(_existing_plan.get("agent_id") or ""):
        raise HTTPException(
            status_code=422, detail="An agent cannot review their own coaching plan"
        )
    try:
        res = coaching_store.record_plan_review(
            plan_id,
            body,
            idempotency_scope=f"coaching_plan_review:{plan_id}",
            idempotency_key=idem_key,
        )
    except (CoachingIdempotencyConflictError, CoachingRevisionConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if res is None:
        raise HTTPException(status_code=404, detail="Coaching plan not found")
    plan, replayed = res
    return CoachingPlanResponse(plan=plan, idempotent_replay=replayed)
