"""Deterministic coaching development plans and before/after progress evaluation (PR 09)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .call_identity import parse_aware_timestamp_utc

CAUSATION_DISCLAIMER = (
    "Visar förändring före och efter genomförd coachingsession utifrån jämförbara "
    "observerade samtal; visar inte ensam orsakssamband."
)


class PlanSelectionRules(BaseModel):
    """Explicit cohort filter and minimum sample threshold for comparable calls."""

    model_config = ConfigDict(extra="forbid")

    call_type: str | None = "support"
    min_calls: int = Field(default=10, ge=1, le=500)
    policy_requires_timeframe: bool = True
    exclude_abrupt_endings: bool = True
    exclude_unknown_role: bool = True
    deduplicate: bool = True

    @field_validator("call_type")
    @classmethod
    def _norm_call_type(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        return cleaned or None


class CreateCoachingPlanInput(BaseModel):
    """Strict input for `POST /coaching/plans`."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    behavior: Literal["pending_owner_and_timeframe"] = "pending_owner_and_timeframe"
    selection_rules: PlanSelectionRules = Field(
        default_factory=lambda: PlanSelectionRules(min_calls=10)
    )
    baseline_start: str
    baseline_end: str
    metric_version: str = "coaching_support_v2"
    target_rate: float = Field(..., gt=0.0, le=1.0)
    exercise: str
    follow_up_date: str
    created_by: str = "coach"

    @field_validator("agent_id", "metric_version", "exercise", "created_by")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_chronology(self) -> CreateCoachingPlanInput:
        start_dt = parse_aware_timestamp_utc(self.baseline_start)
        end_dt = parse_aware_timestamp_utc(self.baseline_end)
        follow_dt = parse_aware_timestamp_utc(self.follow_up_date)
        if start_dt is None or end_dt is None or follow_dt is None:
            raise ValueError(
                "baseline_start, baseline_end, and follow_up_date must include timezone offsets"
            )
        if not (start_dt < end_dt <= follow_dt):
            raise ValueError(
                "Invalid plan chronology: require baseline_start < baseline_end <= follow_up_date"
            )
        self.baseline_start = start_dt.isoformat()
        self.baseline_end = end_dt.isoformat()
        self.follow_up_date = follow_dt.isoformat()
        return self


class CreateCoachingSessionInput(BaseModel):
    """Strict input for `POST /coaching/plans/{plan_id}/sessions`."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(..., ge=1)
    held_at: str
    agreement: str
    next_step: str
    next_check_in: str
    coach_id: str = "coach"

    @field_validator("agreement", "next_step", "coach_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Session field must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_times(self) -> CreateCoachingSessionInput:
        held_dt = parse_aware_timestamp_utc(self.held_at)
        next_dt = parse_aware_timestamp_utc(self.next_check_in)
        if held_dt is None or next_dt is None:
            raise ValueError("held_at and next_check_in must include timezone offsets")
        if next_dt < held_dt:
            raise ValueError("Invalid session chronology: next_check_in cannot precede held_at")
        self.held_at = held_dt.isoformat()
        self.next_check_in = next_dt.isoformat()
        return self


class CreateCoachingPlanReviewInput(BaseModel):
    """Strict input for `POST /coaching/plans/{plan_id}/reviews`."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(..., ge=1)
    decision: Literal["continue", "modify", "close"]
    rationale: str
    reviewer_id: str = "coach"
    new_target_rate: float | None = Field(default=None, gt=0.0, le=1.0)
    new_follow_up_date: str | None = None
    new_exercise: str | None = None

    @field_validator("rationale", "reviewer_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Review field must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _validate_modify_fields(self) -> CreateCoachingPlanReviewInput:
        if self.new_follow_up_date is not None:
            dt = parse_aware_timestamp_utc(self.new_follow_up_date)
            if dt is None:
                raise ValueError("new_follow_up_date must include a timezone offset")
            self.new_follow_up_date = dt.isoformat()
        if self.new_exercise is not None:
            self.new_exercise = self.new_exercise.strip()
            if not self.new_exercise:
                raise ValueError("new_exercise must not be empty when provided")
        return self


def _extract_results(doc: dict[str, Any]) -> dict[str, Any]:
    raw_report = doc.get("report")
    if not isinstance(raw_report, dict):
        return {}
    raw_results = raw_report.get("results")
    return raw_results if isinstance(raw_results, dict) else {}


def _extract_turn_anchor(results: dict[str, Any]) -> str | None:
    ctrl = results.get("conversation_control")
    if isinstance(ctrl, dict):
        needs = ctrl.get("needs")
        if isinstance(needs, list):
            for need in needs:
                if not isinstance(need, dict):
                    continue
                action_turns = need.get("action_turns")
                if isinstance(action_turns, list) and action_turns:
                    return str(action_turns[0])
                if need.get("opening_turn"):
                    return str(need["opening_turn"])
    clos = results.get("call_closure")
    if isinstance(clos, dict):
        refs = clos.get("evidence_refs")
        if isinstance(refs, list) and refs and isinstance(refs[0], dict) and refs[0].get("turn_id"):
            return str(refs[0]["turn_id"])
    return None


def _evaluate_pending_owner_timeframe(
    results: dict[str, Any],
    *,
    policy_requires_timeframe: bool,
) -> tuple[bool | None, str | None]:
    """Return (passed_bool, exclusion_reason) for ``pending_owner_and_timeframe``."""
    ctrl = results.get("conversation_control")
    clos = results.get("call_closure")
    qa = results.get("qa") or results.get("compliance_qa")

    if isinstance(ctrl, dict) and isinstance(ctrl.get("needs"), list):
        pending_needs = [
            n for n in ctrl["needs"] if isinstance(n, dict) and n.get("status") == "pending"
        ]
        if pending_needs:
            passed = all(
                n.get("owner") is True
                and (n.get("timeframe") is True if policy_requires_timeframe else True)
                for n in pending_needs
            )
            return passed, None

    if isinstance(clos, dict) and clos.get("resolution_status") == "pending":
        ownership = clos.get("ownership")
        if isinstance(ownership, dict):
            owner_ok = ownership.get("owner") is True
            tf_ok = ownership.get("timeframe") is True if policy_requires_timeframe else True
            return (owner_ok and tf_ok), None

    if isinstance(qa, dict) and qa.get("resolution_status") == "pending":
        owner_ok = qa.get("resolution_owner") is True
        tf_ok = qa.get("resolution_timeframe") is True if policy_requires_timeframe else True
        return (owner_ok and tf_ok), None

    return None, "not_applicable_no_pending_followup"


def compute_plan_progress(
    plan: dict[str, Any],
    calls: Sequence[dict[str, Any]],
    *,
    deleted_call_ids: set[str] | frozenset[str] = frozenset(),
    sessions: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Compute privacy-safe before/after cohort progress, exclusions, and example links."""
    rules_raw = plan.get("selection_rules")
    rules = PlanSelectionRules.model_validate(rules_raw if isinstance(rules_raw, dict) else {})
    target_agent = str(plan.get("agent_id") or "")
    target_rate = float(plan.get("target_rate") or 0.9)

    base_start = parse_aware_timestamp_utc(plan.get("baseline_start"))
    base_end = parse_aware_timestamp_utc(plan.get("baseline_end"))
    assert base_start is not None and base_end is not None

    # Fas 03 / A6-A7: the after-window starts at the earliest *valid* held
    # coaching session, never at baseline_end and never at sessions[0] order.
    # A session counts only inside [baseline_end, follow_up_date].
    follow_up_dt = parse_aware_timestamp_utc(plan.get("follow_up_date"))
    valid_session_times: list[datetime] = []
    for sess in sessions:
        held_dt = parse_aware_timestamp_utc(sess.get("held_at") if isinstance(sess, dict) else None)
        if held_dt is None:
            continue
        if held_dt < base_end:
            continue
        if follow_up_dt is not None and held_dt > follow_up_dt:
            continue
        valid_session_times.append(held_dt)
    has_session = bool(valid_session_times)
    session_anchor: datetime = min(valid_session_times) if valid_session_times else base_end

    exclusions: list[dict[str, str]] = []
    before_items: list[dict[str, Any]] = []
    after_items: list[dict[str, Any]] = []
    seen_dedup: set[str] = set()
    included_revisions: list[tuple[str, int]] = []

    ordered_calls = sorted(calls, key=lambda c: str(c.get("id") or ""))
    for doc in ordered_calls:
        cid = str(doc.get("id") or "")
        if not cid:
            continue
        if cid in deleted_call_ids:
            exclusions.append({"call_id": cid, "reason": "call_deleted"})
            continue

        if doc.get("agent_id") != target_agent:
            exclusions.append({"call_id": cid, "reason": "wrong_agent"})
            continue
        if doc.get("assignment_status") != "verified":
            exclusions.append({"call_id": cid, "reason": "unverified_agent_assignment"})
            continue
        if rules.call_type is not None:
            ct = str(doc.get("call_type") or "").strip().lower()
            if ct != rules.call_type:
                exclusions.append({"call_id": cid, "reason": "wrong_call_type"})
                continue

        occ_dt = parse_aware_timestamp_utc(doc.get("occurred_at"))
        if occ_dt is None:
            exclusions.append({"call_id": cid, "reason": "missing_occurred_at"})
            continue

        dedup_key = str(doc.get("input_fingerprint") or cid)
        if rules.deduplicate and dedup_key in seen_dedup:
            exclusions.append({"call_id": cid, "reason": "duplicate_call"})
            continue
        seen_dedup.add(dedup_key)

        results = _extract_results(doc)
        ctrl = results.get("conversation_control")
        clos = results.get("call_closure")
        qa = results.get("qa") or results.get("compliance_qa")

        if rules.exclude_unknown_role:
            has_unverified_role = (
                isinstance(ctrl, dict) and ctrl.get("has_verified_agent") is False
            ) or (isinstance(qa, dict) and qa.get("not_evaluable_reason") == "no_agent_turns")
            if has_unverified_role:
                exclusions.append({"call_id": cid, "reason": "unknown_speaker_role"})
                continue

        ending_type = str(
            (clos.get("ending_type") if isinstance(clos, dict) else None)
            or (qa.get("ending_type") if isinstance(qa, dict) else None)
            or "normal"
        )
        completeness = str(
            (ctrl.get("transcript_completeness") if isinstance(ctrl, dict) else None)
            or (clos.get("transcript_completeness") if isinstance(clos, dict) else None)
            or "complete"
        )
        if rules.exclude_abrupt_endings and (
            ending_type in {"recording_cut", "dropped_call", "missing_ending"}
            or completeness == "partial_history"
        ):
            exclusions.append(
                {
                    "call_id": cid,
                    "reason": (
                        f"uncertain_ending:{ending_type}"
                        if ending_type != "normal"
                        else "partial_history"
                    ),
                }
            )
            continue

        passed_behavior, not_app_reason = _evaluate_pending_owner_timeframe(
            results,
            policy_requires_timeframe=rules.policy_requires_timeframe,
        )
        if passed_behavior is None:
            exclusions.append({"call_id": cid, "reason": not_app_reason or "not_applicable"})
            continue

        rev_num = int(doc.get("revision") or 1)
        entry = {
            "call_id": cid,
            "occurred_at": occ_dt.isoformat(),
            "turn_id": _extract_turn_anchor(results),
            "passed": bool(passed_behavior),
            "revision": rev_num,
        }

        if base_start <= occ_dt < base_end:
            before_items.append(entry)
            included_revisions.append((cid, rev_num))
        elif (
            has_session
            and occ_dt >= session_anchor
            and (follow_up_dt is None or occ_dt <= follow_up_dt)
        ):
            after_items.append(entry)
            included_revisions.append((cid, rev_num))
        elif has_session and follow_up_dt is not None and occ_dt > follow_up_dt:
            exclusions.append({"call_id": cid, "reason": "after_follow_up_window"})
        else:
            exclusions.append({"call_id": cid, "reason": "outside_plan_windows"})

    before_den = len(before_items)
    before_num = sum(1 for it in before_items if it["passed"])
    after_den = len(after_items)
    after_num = sum(1 for it in after_items if it["passed"])

    before_raw = (before_num / before_den) if before_den > 0 else None
    after_raw = (after_num / after_den) if after_den > 0 else None
    before_rate = round(before_raw, 4) if before_raw is not None else None
    after_rate = round(after_raw, 4) if after_raw is not None else None

    # Staleness is evaluated BEFORE status (Fas 03 / A7): a stale comparison
    # outranks target_reached and hides the after/delta change entirely.
    locked = plan.get("baseline_snapshot")
    stale_reasons: list[str] = list(plan.get("stale_reasons") or [])
    comparison_stale = bool(plan.get("comparison_stale"))
    current_before_pairs = sorted((it["call_id"], it["revision"]) for it in before_items)
    if isinstance(locked, dict):
        locked_calls = set(locked.get("call_ids") or [])
        if locked_calls & set(deleted_call_ids):
            comparison_stale = True
            if "underlying_call_deleted" not in stale_reasons:
                stale_reasons.append("underlying_call_deleted")
        locked_pairs = sorted(
            (str(p[0]), int(p[1])) for p in (locked.get("call_revisions") or []) if len(p) == 2
        )
        if locked_pairs != current_before_pairs:
            comparison_stale = True
            if "baseline_cohort_changed_after_lock" not in stale_reasons:
                stale_reasons.append("baseline_cohort_changed_after_lock")

    # Status precedence: stale > waiting_for_session > too_early > target/in_progress.
    # Rates/delta are hidden (None) whenever the comparison is not assessable.
    status: Literal[
        "comparison_stale",
        "waiting_for_session",
        "too_early_to_assess",
        "in_progress",
        "target_reached",
    ]
    if comparison_stale:
        status = "comparison_stale"
        status_label = "Jämförelse inaktuell"
        after_rate = None
        delta_pp = None
    elif not has_session:
        status = "waiting_for_session"
        status_label = "Väntar på coachningssession"
        after_rate = None
        delta_pp = None
    elif after_den < rules.min_calls or before_den == 0:
        status = "too_early_to_assess"
        status_label = "För tidigt att bedöma"
        delta_pp = (
            round((after_raw - before_raw) * 100.0, 1)
            if after_raw is not None and before_raw is not None
            else None
        )
    elif after_raw is not None and after_raw >= target_rate:
        status = "target_reached"
        status_label = "Mål uppnått"
        delta_pp = round((after_raw - before_raw) * 100.0, 1) if before_raw is not None else None
    else:
        status = "in_progress"
        status_label = "Pågående uppföljning"
        delta_pp = (
            round((after_raw - before_raw) * 100.0, 1)
            if before_raw is not None and after_raw is not None
            else None
        )

    base_calc_rev = int(plan.get("calculation_revision") or 1)
    effective_calc_rev = base_calc_rev + (1 if comparison_stale else 0)
    cohort_digest = hashlib.sha256(
        json.dumps(
            {
                "before": current_before_pairs,
                "after": sorted((it["call_id"], it["revision"]) for it in after_items),
                "deleted_overlap": sorted(set(deleted_call_ids)),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:10]

    ordered_examples_pool = [*after_items, *before_items]
    pos_examples = [
        {
            "call_id": it["call_id"],
            "occurred_at": it["occurred_at"],
            "turn_id": it["turn_id"],
            "passed": True,
            "label": "Positivt exempel (ansvarig och tidsram angivna)",
        }
        for it in ordered_examples_pool
        if it["passed"]
    ][:3]
    dev_examples = [
        {
            "call_id": it["call_id"],
            "occurred_at": it["occurred_at"],
            "turn_id": it["turn_id"],
            "passed": False,
            "label": "Utvecklingsexempel (saknar ansvarig eller tidsram)",
        }
        for it in ordered_examples_pool
        if not it["passed"]
    ][:3]

    return {
        "plan_id": str(plan.get("plan_id") or ""),
        "agent_id": target_agent,
        "behavior": str(plan.get("behavior") or "pending_owner_and_timeframe"),
        "metric_version": str(plan.get("metric_version") or "coaching_support_v2"),
        "target_rate": target_rate,
        "min_calls": rules.min_calls,
        "before_start": base_start.isoformat(),
        "before_end": base_end.isoformat(),
        "after_start": session_anchor.isoformat(),
        "before_numerator": before_num,
        "before_denominator": before_den,
        "before_rate": before_rate,
        "after_numerator": after_num,
        "after_denominator": after_den,
        "after_rate": after_rate,
        "delta_pp": delta_pp,
        "status": status,
        "status_label": status_label,
        "has_session": has_session,
        "baseline_locked": isinstance(locked, dict),
        "comparison_stale": comparison_stale,
        "stale_reasons": stale_reasons,
        "calculation_revision": effective_calc_rev,
        "cohort_digest": cohort_digest,
        "before_call_ids": [it["call_id"] for it in before_items],
        "after_call_ids": [it["call_id"] for it in after_items],
        "exclusions": exclusions,
        "positive_examples": pos_examples,
        "development_examples": dev_examples,
        "causation_disclaimer": CAUSATION_DISCLAIMER,
    }


__all__ = [
    "CAUSATION_DISCLAIMER",
    "CreateCoachingPlanInput",
    "CreateCoachingPlanReviewInput",
    "CreateCoachingSessionInput",
    "PlanSelectionRules",
    "compute_plan_progress",
]
