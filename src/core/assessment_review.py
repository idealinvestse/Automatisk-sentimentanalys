"""Immutable QA assessment revisions and separate coach review overlay (PR 08).

Each QA scoring run produces an append-only, immutable ``AssessmentRevision`` tagged
with ``call_id``, ``report_revision``, ``scorecard_name``/``version``,
``assessment_method_version``, ``prompt_version``, and ``model_id``.

Human coach reviews are persisted as separate ``CoachReviewEvent`` records
containing ``original_decision``, ``new_decision``, ``reason``, timestamp, and
evidence references. After a call is re-analyzed, reviews belonging to prior
revisions remain in ``stale_reviews`` and are never silently re-applied.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssessmentRevision(BaseModel):
    """Immutable snapshot of an automated QA assessment for one report revision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment_id: str
    call_id: str
    report_revision: int = Field(..., ge=1)
    scorecard_name: str
    scorecard_version: str
    assessment_method_version: str
    prompt_version: str | None = None
    model_id: str | None = None
    created_at: str
    overall_qa_score: float | None = None
    partial_qa_score: float | None = None
    coverage: float | None = None
    passed: bool | None = None
    status: Literal["passed", "failed", "not_evaluable"] = "not_evaluable"
    critical_status: Literal["passed", "failed", "not_applicable", "not_evaluable"] = (
        "not_applicable"
    )
    approval_blocked: bool = False
    approval_block_reasons: tuple[str, ...] = ()
    criteria_decisions: dict[str, str] = Field(default_factory=dict)
    critical_decisions: dict[str, str] = Field(default_factory=dict)
    qa_snapshot: dict[str, Any] = Field(default_factory=dict)


class CoachReviewEvent(BaseModel):
    """Append-only human coach review overlay anchored to one AssessmentRevision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    review_id: str
    assessment_id: str
    call_id: str
    report_revision: int = Field(..., ge=1)
    target_type: Literal["criterion", "critical_obligation", "overall"]
    target_id: str
    action: Literal["accept", "modify", "reject"]
    original_decision: str
    new_decision: str
    reason: str
    reviewer_id: str
    # Fas 04 / COACH-03: how reviewer_id was established. Historical events
    # without the field are client-declared by definition.
    actor_source: Literal["server_configured", "client_declared"] = "client_declared"
    reviewed_at: str
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("reason", "reviewer_id", "new_decision", "target_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Review field must not be empty")
        return cleaned


class AssessmentInvalidationEvent(BaseModel):
    """Append-only invalidation marker for rolled-back or withdrawn assessments (PR 10)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    invalidation_id: str
    assessment_id: str
    call_id: str
    reason: str
    invalidated_by: str
    invalidated_at: str

    @field_validator("invalidation_id", "assessment_id", "call_id", "reason", "invalidated_by")
    @classmethod
    def _non_empty_inv(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Invalidation field must not be empty")
        return cleaned


def _extract_criteria_decisions(qa_result: dict[str, Any]) -> dict[str, str]:
    decisions: dict[str, str] = {}
    for item in qa_result.get("criteria_results") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        cid = str(item["id"])
        status = item.get("status")
        if isinstance(status, str) and status:
            decisions[cid] = status
        else:
            p = item.get("passed")
            decisions[cid] = "not_evaluable" if p is None else ("passed" if p else "failed")
    return decisions


def _extract_critical_decisions(qa_result: dict[str, Any]) -> dict[str, str]:
    decisions: dict[str, str] = {}
    for item in qa_result.get("critical_obligations") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        decisions[str(item["id"])] = str(item.get("status") or "not_evaluable")
    return decisions


def build_assessment_revision(
    *,
    call_id: str,
    report_revision: int,
    qa_result: dict[str, Any],
    model_id: str | None = None,
    prompt_version: str | None = None,
    assessment_id: str | None = None,
    created_at: str | None = None,
) -> AssessmentRevision:
    """Create an immutable AssessmentRevision from a QA scoring dict."""
    snapshot = copy.deepcopy(qa_result)
    scorecard_name = str(snapshot.get("scorecard_name") or "unknown")
    scorecard_version = str(snapshot.get("scorecard_version") or "0")
    method_version = str(snapshot.get("assessment_method_version") or "qa_closure_resolution_v2")
    criteria_decisions = _extract_criteria_decisions(snapshot)
    critical_decisions = _extract_critical_decisions(snapshot)

    if assessment_id is None:
        canonical = json.dumps(
            {
                "call_id": call_id,
                "report_revision": report_revision,
                "scorecard_name": scorecard_name,
                "scorecard_version": scorecard_version,
                "assessment_method_version": method_version,
                "prompt_version": prompt_version,
                "model_id": model_id,
                "criteria_decisions": criteria_decisions,
                "critical_decisions": critical_decisions,
                "status": snapshot.get("status"),
                "overall_qa_score": snapshot.get("overall_qa_score"),
                "coverage": snapshot.get("coverage"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        assessment_id = f"asm_{call_id}_r{report_revision}_{digest}"

    raw_status = snapshot.get("status")
    status: Literal["passed", "failed", "not_evaluable"] = (
        raw_status
        if raw_status in {"passed", "failed", "not_evaluable"}
        else ("passed" if snapshot.get("passed") is True else "not_evaluable")
    )
    raw_crit_status = snapshot.get("critical_status")
    crit_status: Literal["passed", "failed", "not_applicable", "not_evaluable"] = (
        raw_crit_status
        if raw_crit_status in {"passed", "failed", "not_applicable", "not_evaluable"}
        else "not_applicable"
    )

    return AssessmentRevision(
        assessment_id=assessment_id,
        call_id=call_id,
        report_revision=report_revision,
        scorecard_name=scorecard_name,
        scorecard_version=scorecard_version,
        assessment_method_version=method_version,
        prompt_version=prompt_version,
        model_id=model_id,
        created_at=created_at or str(snapshot.get("computed_at") or datetime.now(UTC).isoformat()),
        overall_qa_score=snapshot.get("overall_qa_score"),
        partial_qa_score=snapshot.get("partial_qa_score"),
        coverage=snapshot.get("coverage"),
        passed=snapshot.get("passed"),
        status=status,
        critical_status=crit_status,
        approval_blocked=bool(snapshot.get("approval_blocked", False)),
        approval_block_reasons=tuple(
            str(r) for r in (snapshot.get("approval_block_reasons") or [])
        ),
        criteria_decisions=criteria_decisions,
        critical_decisions=critical_decisions,
        qa_snapshot=snapshot,
    )


def create_coach_review_event(
    *,
    revision: AssessmentRevision,
    target_type: Literal["criterion", "critical_obligation", "overall"],
    target_id: str,
    action: Literal["accept", "modify", "reject"],
    new_decision: str,
    reason: str,
    reviewer_id: str,
    evidence_refs: Sequence[dict[str, Any]] | None = None,
    actor_source: Literal["server_configured", "client_declared"] = "client_declared",
) -> CoachReviewEvent:
    """Create a validated CoachReviewEvent referencing an immutable AssessmentRevision."""
    if target_type == "criterion":
        if target_id not in revision.criteria_decisions:
            raise ValueError(f"Unknown criterion target_id: {target_id!r}")
        orig = revision.criteria_decisions[target_id]
    elif target_type == "critical_obligation":
        if target_id not in revision.critical_decisions:
            raise ValueError(f"Unknown critical_obligation target_id: {target_id!r}")
        orig = revision.critical_decisions[target_id]
    else:
        orig = revision.status

    return CoachReviewEvent(
        review_id=f"crev_{uuid.uuid4().hex[:12]}",
        assessment_id=revision.assessment_id,
        call_id=revision.call_id,
        report_revision=revision.report_revision,
        target_type=target_type,
        target_id=target_id,
        action=action,
        original_decision=orig,
        new_decision=new_decision,
        reason=reason,
        reviewer_id=reviewer_id,
        actor_source=actor_source,
        reviewed_at=datetime.now(UTC).isoformat(),
        evidence_refs=[copy.deepcopy(r) for r in (evidence_refs or []) if isinstance(r, dict)],
    )


def resolve_assessment_state(
    revisions_raw: Sequence[dict[str, Any] | AssessmentRevision],
    reviews_raw: Sequence[dict[str, Any] | CoachReviewEvent],
    invalidations_raw: Sequence[dict[str, Any] | AssessmentInvalidationEvent] = (),
) -> dict[str, Any]:
    """Resolve current revision, active overlays, stale prior reviews, and invalidations."""
    revisions = [
        rev if isinstance(rev, AssessmentRevision) else AssessmentRevision.model_validate(rev)
        for rev in revisions_raw
    ]
    revisions.sort(key=lambda r: r.report_revision)

    reviews = [
        ev if isinstance(ev, CoachReviewEvent) else CoachReviewEvent.model_validate(ev)
        for ev in reviews_raw
    ]
    invalidations = [
        inv
        if isinstance(inv, AssessmentInvalidationEvent)
        else AssessmentInvalidationEvent.model_validate(inv)
        for inv in invalidations_raw
    ]
    invalidated_ids = {inv.assessment_id for inv in invalidations}

    if not revisions:
        return {
            "current_revision": None,
            "revisions": [],
            "active_reviews": [],
            "stale_reviews": [r.model_dump(mode="json") for r in reviews],
            "has_stale_reviews": bool(reviews),
            "effective_decisions": {},
            "invalidated_assessment_ids": sorted(invalidated_ids),
            "invalidations": [inv.model_dump(mode="json") for inv in invalidations],
            "current_revision_invalidated": False,
            "fallback_revision": None,
            "readable_revision": None,
        }

    current = revisions[-1]
    current_invalidated = current.assessment_id in invalidated_ids
    fallback_rev = None
    if current_invalidated:
        for prior in reversed(revisions[:-1]):
            if prior.assessment_id not in invalidated_ids:
                fallback_rev = prior
                break
    readable = fallback_rev if (current_invalidated and fallback_rev is not None) else current

    active: list[CoachReviewEvent] = []
    stale: list[CoachReviewEvent] = []
    for ev in reviews:
        if (
            ev.assessment_id == current.assessment_id
            and ev.report_revision == current.report_revision
        ):
            active.append(ev)
        else:
            stale.append(ev)

    effective: dict[str, dict[str, Any]] = {
        cid: {
            "target_type": "criterion",
            "original_decision": dec,
            "effective_decision": dec,
            "reviewed": False,
            "review_id": None,
            "action": None,
            "reason": None,
            "reviewer_id": None,
        }
        for cid, dec in current.criteria_decisions.items()
    }
    for cr_id, cr_dec in current.critical_decisions.items():
        effective[f"critical:{cr_id}"] = {
            "target_type": "critical_obligation",
            "original_decision": cr_dec,
            "effective_decision": cr_dec,
            "reviewed": False,
            "review_id": None,
            "action": None,
            "reason": None,
            "reviewer_id": None,
        }

    for ev in active:
        key = (
            f"critical:{ev.target_id}" if ev.target_type == "critical_obligation" else ev.target_id
        )
        effective[key] = {
            "target_type": ev.target_type,
            "original_decision": ev.original_decision,
            "effective_decision": ev.new_decision,
            "reviewed": True,
            "review_id": ev.review_id,
            "action": ev.action,
            "reason": ev.reason,
            "reviewer_id": ev.reviewer_id,
            "reviewed_at": ev.reviewed_at,
        }

    return {
        "current_revision": current.model_dump(mode="json"),
        "revisions": [r.model_dump(mode="json") for r in revisions],
        "active_reviews": [r.model_dump(mode="json") for r in active],
        "stale_reviews": [r.model_dump(mode="json") for r in stale],
        "has_stale_reviews": bool(stale),
        "effective_decisions": effective,
        "invalidated_assessment_ids": sorted(invalidated_ids),
        "invalidations": [inv.model_dump(mode="json") for inv in invalidations],
        "current_revision_invalidated": current_invalidated,
        "fallback_revision": fallback_rev.model_dump(mode="json") if fallback_rev else None,
        "readable_revision": readable.model_dump(mode="json"),
    }


__all__ = [
    "AssessmentInvalidationEvent",
    "AssessmentRevision",
    "CoachReviewEvent",
    "build_assessment_revision",
    "create_coach_review_event",
    "resolve_assessment_state",
]
