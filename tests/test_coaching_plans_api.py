"""Tests for PR 09: longitudinal coaching plans, SQLite store, idempotency, chronology, and deletion cascade."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.call_store import CallStore
from src.api.settings import get_api_settings
from src.core.coaching_plans import CreateCoachingPlanInput, PlanSelectionRules
from src.core.coaching_store import (
    CoachingIdempotencyConflictError,
    SQLiteCoachingStore,
)


def _make_support_call_report(
    *,
    owner: bool,
    timeframe: bool,
    ending_type: str = "normal",
    has_verified_agent: bool = True,
    has_pending: bool = True,
    turn_id: str = "t2",
) -> dict[str, Any]:
    need_status = "pending" if has_pending else "confirmed_resolved"
    res_status = "pending" if has_pending else "confirmed_resolved"
    return {
        "results": {
            "conversation_control": {
                "method_version": "conversation_control_v1",
                "status": "evaluated" if has_verified_agent else "not_evaluable",
                "transcript_completeness": "complete",
                "ending_type": ending_type,
                "has_verified_agent": has_verified_agent,
                "needs": [
                    {
                        "need_id": "need_1",
                        "topic_key": "invoice",
                        "opening_turn": "t1",
                        "affected_turns": ["t1", turn_id],
                        "status": need_status,
                        "action_turns": [turn_id],
                        "owner": owner,
                        "timeframe": timeframe,
                    }
                ],
            },
            "call_closure": {
                "method_version": "call_closure_v1",
                "status": "evaluated" if has_verified_agent else "not_evaluable",
                "transcript_completeness": "complete",
                "ending_type": ending_type,
                "normal_closing_status": "not_evaluable" if ending_type != "normal" else "passed",
                "closure_status": "not_evaluable" if ending_type != "normal" else "passed",
                "closure_reason": ending_type,
                "resolution_status": res_status,
                "confirmed_resolved": not has_pending,
                "ownership": {"owner": owner, "timeframe": timeframe, "channels": []},
                "evidence_refs": [{"turn_id": turn_id, "role": "agent", "quote": "[omitted]"}],
            },
            "qa": {
                "scorecard_name": "Coaching_Support_QA_v2",
                "scorecard_version": "2.0",
                "assessment_method_version": "qa_coaching_support_v2",
                "status": "passed" if (owner and timeframe) else "failed",
                "coverage": 1.0,
                "overall_qa_score": 88.0 if (owner and timeframe) else 62.0,
                "passed": owner and timeframe,
                "resolution_status": res_status,
                "resolution_owner": owner,
                "resolution_timeframe": timeframe,
                "ending_type": ending_type,
                "criteria_results": [
                    {
                        "id": "ownership",
                        "description": "Ownership",
                        "weight": 10,
                        "status": "passed" if (owner and timeframe) else "failed",
                        "passed": owner and timeframe,
                        "score": 1.0 if (owner and timeframe) else 0.0,
                        "detection_method": "rule-based",
                        "evidence_spans": [
                            {"text": "Jag återkommer", "speaker_role": "agent", "turn_index": 1}
                        ],
                    }
                ],
                "critical_obligations": [],
                "critical_status": "not_applicable",
            },
        }
    }


def _seed_call(
    store: CallStore,
    call_id: str,
    *,
    agent_id: str | None = "agent_sara",
    assignment_status: str = "verified",
    call_type: str | None = "support",
    occurred_at: str = "2026-03-05T10:00:00Z",
    fingerprint: str | None = None,
    owner: bool = True,
    timeframe: bool = True,
    ending_type: str = "normal",
    has_verified_agent: bool = True,
    has_pending: bool = True,
) -> dict[str, Any]:
    return store.save(
        call_id,
        {
            "status": "completed",
            "agent_id": agent_id,
            "assignment_status": assignment_status,
            "assignment_source": "operator_manual"
            if assignment_status == "verified"
            else "unverified_hint",
            "occurred_at": occurred_at,
            "call_type": call_type,
            "input_fingerprint": fingerprint or f"fp_{call_id}",
            "report": _make_support_call_report(
                owner=owner,
                timeframe=timeframe,
                ending_type=ending_type,
                has_verified_agent=has_verified_agent,
                has_pending=has_pending,
            ),
        },
        allow_verified_create=True,
    )


def test_sqlite_store_atomicity_rollback_and_restart(tmp_path) -> None:
    store = SQLiteCoachingStore(tmp_path)
    body = CreateCoachingPlanInput(
        agent_id="agent_sara",
        selection_rules=PlanSelectionRules(call_type="support", min_calls=10),
        baseline_start="2026-03-01T00:00:00Z",
        baseline_end="2026-03-10T00:00:00Z",
        target_rate=0.9,
        exercise="Alltid ange ansvarig och exakt klockslag",
        follow_up_date="2026-03-25T00:00:00Z",
        created_by="coach_anna",
    )
    created, replayed = store.create_plan(body, idempotency_scope="create", idempotency_key="k1")
    assert replayed is False
    # Identical retry returns same plan
    retried, replayed2 = store.create_plan(body, idempotency_scope="create", idempotency_key="k1")
    assert replayed2 is True
    assert retried["plan_id"] == created["plan_id"]

    # Reused key with different payload raises conflict
    changed = body.model_copy(update={"target_rate": 0.85})
    with pytest.raises(CoachingIdempotencyConflictError):
        store.create_plan(changed, idempotency_scope="create", idempotency_key="k1")

    # Simulated mid-transaction failure rolls back completely without partial row
    def _broken_tx(cur: Any) -> None:
        cur.execute(
            "INSERT INTO deleted_call_tombstones (call_id, deleted_at, affected_plan_ids_json) VALUES (?, ?, '[]')",
            ("ghost_call", "2026-03-12T00:00:00Z"),
        )
        raise RuntimeError("simulated disk error")

    with pytest.raises(RuntimeError):
        store._run_tx(_broken_tx)
    assert "ghost_call" not in store.list_deleted_call_ids()
    store.close()

    # Restarting store reads persisted state reliably
    reopened = SQLiteCoachingStore(tmp_path)
    assert reopened.get_plan(created["plan_id"]) is not None
    assert "ghost_call" not in reopened.list_deleted_call_ids()
    reopened.close()


def test_red_team_a6_a7_session_required_and_stale_precedence() -> None:
    """A6/A7: no session -> waiting (no target); stale outranks target."""
    from src.core.coaching_plans import compute_plan_progress

    class _FakeStore:
        def save(self, cid, data, **_kw):  # type: ignore[no-untyped-def]
            return dict(data, id=cid)

    calls = [
        _seed_call(
            _FakeStore(),
            str(i),
            owner=i > 0,
            occurred_at="2026-03-05T10:00:00Z" if i == 0 else "2026-04-04T10:00:00Z",
        )
        for i in range(21)
    ]
    plan: dict = {
        "agent_id": "agent_sara",
        "baseline_start": "2026-03-01T00:00:00Z",
        "baseline_end": "2026-04-01T00:00:00Z",
        "follow_up_date": "2026-04-10T00:00:00Z",
        "target_rate": 0.9,
        "selection_rules": {"call_type": "support", "min_calls": 10},
    }

    no_session = compute_plan_progress(plan, calls, sessions=[])
    assert no_session["status"] == "waiting_for_session"
    assert no_session["has_session"] is False
    assert no_session["after_rate"] is None
    assert no_session["delta_pp"] is None
    assert no_session["before_denominator"] == 1

    stale = compute_plan_progress(
        {**plan, "comparison_stale": True},
        calls,
        sessions=[{"held_at": "2026-04-02T09:00:00Z"}],
    )
    assert stale["status"] == "comparison_stale"
    assert stale["after_rate"] is None
    assert stale["delta_pp"] is None

    valid = compute_plan_progress(
        plan,
        calls,
        sessions=[
            {"held_at": "2026-04-03T09:00:00Z"},
            {"held_at": "2026-04-02T09:00:00Z"},
        ],
    )
    assert valid["has_session"] is True
    assert valid["after_start"] == "2026-04-02T09:00:00+00:00"
    assert valid["status"] == "target_reached"


def test_pr09_assessment_review_endpoints_and_conflicts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SENTIMENT_API_KEY", "secret-key")
    get_api_settings.cache_clear()
    client = TestClient(create_app())
    headers = {"X-API-Key": "secret-key"}

    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]
    saved = _seed_call(cstore, "call_rev_1", owner=True, timeframe=False)
    asm_id = saved["assessment_revisions"][0]["assessment_id"]

    # Missing auth -> 401
    assert client.get("/calls/call_rev_1/assessment").status_code == 401
    assert client.get("/calls/missing_call/assessment", headers=headers).status_code == 404

    resp = client.get("/calls/call_rev_1/assessment", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["current_revision"]["assessment_id"] == asm_id
    assert body["coverage"] == 1.0
    assert len(body["evidence_refs"]) == 1

    review_payload = {
        "expected_revision": 1,
        "target_type": "criterion",
        "target_id": "ownership",
        "action": "modify",
        "new_decision": "not_evaluable",
        "reason": "Kunden lade på innan tidsram hann nämnas.",
        "reviewer_id": "coach_anna",
    }
    # Missing Idempotency-Key -> 422
    assert (
        client.post(
            f"/assessments/{asm_id}/reviews", json=review_payload, headers=headers
        ).status_code
        == 422
    )

    rev_ok = client.post(
        f"/assessments/{asm_id}/reviews",
        json=review_payload,
        headers={**headers, "Idempotency-Key": "idem-rev-1"},
    )
    assert rev_ok.status_code == 200
    assert rev_ok.json()["idempotent_replay"] is False
    assert (
        rev_ok.json()["assessment_state"]["effective_decisions"]["ownership"]["effective_decision"]
        == "not_evaluable"
    )

    # Identical retry returns stored response cleanly
    rev_replay = client.post(
        f"/assessments/{asm_id}/reviews",
        json=review_payload,
        headers={**headers, "Idempotency-Key": "idem-rev-1"},
    )
    assert rev_replay.status_code == 200
    assert rev_replay.json()["idempotent_replay"] is True

    # Changed payload with same Idempotency-Key -> 409
    rev_conflict = client.post(
        f"/assessments/{asm_id}/reviews",
        json={**review_payload, "new_decision": "passed"},
        headers={**headers, "Idempotency-Key": "idem-rev-1"},
    )
    assert rev_conflict.status_code == 409

    # Stale expected_revision -> 409
    stale_rev = client.post(
        f"/assessments/{asm_id}/reviews",
        json={**review_payload, "expected_revision": 1},
        headers={**headers, "Idempotency-Key": "idem-rev-2"},
    )
    assert stale_rev.status_code == 409

    # Missing assessment -> 404
    assert (
        client.post(
            "/assessments/asm_nonexistent/reviews",
            json=review_payload,
            headers={**headers, "Idempotency-Key": "idem-missing"},
        ).status_code
        == 404
    )


def test_pr09_demonstrable_progress_exclusions_chronology_and_delete_cascade(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    get_api_settings.cache_clear()
    client = TestClient(create_app())
    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]

    # Seed 10 comparable baseline support calls in [2026-03-01, 2026-03-10): 4/10 passed
    for i in range(10):
        _seed_call(
            cstore,
            f"before_{i}",
            occurred_at=f"2026-03-0{(i % 8) + 1}T10:00:00Z",
            owner=True,
            timeframe=(i < 4),
        )

    # Seed exclusions: wrong call_type, unverified agent, unknown role, abrupt ending, duplicate fingerprint
    _seed_call(
        cstore,
        "excl_wrong_type",
        call_type="sales",
        occurred_at="2026-03-03T10:00:00Z",
    )
    _seed_call(
        cstore,
        "excl_unverified",
        assignment_status="unverified",
        occurred_at="2026-03-04T10:00:00Z",
    )
    _seed_call(
        cstore,
        "excl_unknown_role",
        has_verified_agent=False,
        occurred_at="2026-03-05T10:00:00Z",
    )
    _seed_call(
        cstore,
        "excl_cut",
        ending_type="recording_cut",
        occurred_at="2026-03-06T10:00:00Z",
    )
    _seed_call(
        cstore,
        "excl_dup",
        fingerprint="fp_before_1",
        occurred_at="2026-03-07T10:00:00Z",
    )

    # Chronology error -> 422
    bad_plan = client.post(
        "/coaching/plans",
        json={
            "agent_id": "agent_sara",
            "behavior": "pending_owner_and_timeframe",
            "baseline_start": "2026-03-10T00:00:00Z",
            "baseline_end": "2026-03-01T00:00:00Z",
            "target_rate": 0.9,
            "exercise": "Övning",
            "follow_up_date": "2026-03-25T00:00:00Z",
        },
        headers={"Idempotency-Key": "plan-bad"},
    )
    assert bad_plan.status_code == 422

    # Valid plan creation (target 9/10 = 0.9, min_calls = 10)
    plan_res = client.post(
        "/coaching/plans",
        json={
            "agent_id": "agent_sara",
            "behavior": "pending_owner_and_timeframe",
            "selection_rules": {"call_type": "support", "min_calls": 10},
            "baseline_start": "2026-03-01T00:00:00Z",
            "baseline_end": "2026-03-10T00:00:00Z",
            "metric_version": "coaching_support_v2",
            "target_rate": 0.9,
            "exercise": "Ange alltid ansvarig + exakt klockslag vid väntande återkoppling",
            "follow_up_date": "2026-03-25T00:00:00Z",
            "created_by": "coach_anna",
        },
        headers={"Idempotency-Key": "plan-create-1"},
    )
    assert plan_res.status_code == 200
    plan = plan_res.json()["plan"]
    pid = plan["plan_id"]

    # Record coaching session with invalid chronology (< baseline_end) -> 422
    bad_sess = client.post(
        f"/coaching/plans/{pid}/sessions",
        json={
            "expected_revision": 1,
            "held_at": "2026-03-05T12:00:00Z",
            "agreement": "Öva på tidsram",
            "next_step": "Granska 10 nya samtal",
            "next_check_in": "2026-03-20T12:00:00Z",
            "coach_id": "coach_anna",
        },
        headers={"Idempotency-Key": "sess-bad"},
    )
    assert bad_sess.status_code == 422

    # Record valid session -> locks baseline_snapshot (4/10)
    sess_res = client.post(
        f"/coaching/plans/{pid}/sessions",
        json={
            "expected_revision": 1,
            "held_at": "2026-03-10T09:00:00Z",
            "agreement": "Ange både ansvarig och klockslag.",
            "next_step": "Följ upp efter 10 samtal.",
            "next_check_in": "2026-03-25T09:00:00Z",
            "coach_id": "coach_anna",
        },
        headers={"Idempotency-Key": "sess-1"},
    )
    assert sess_res.status_code == 200
    assert sess_res.json()["plan"]["baseline_snapshot"]["before_numerator"] == 4
    assert sess_res.json()["plan"]["baseline_snapshot"]["before_denominator"] == 10

    # Add only 3 post-session calls (all passed: 3/3) with min_calls=10 -> "too_early_to_assess"
    for i in range(3):
        _seed_call(
            cstore,
            f"after_{i}",
            occurred_at=f"2026-03-1{i + 1}T10:00:00Z",
            owner=True,
            timeframe=True,
        )
    early_prog = client.get(f"/coaching/plans/{pid}/progress").json()["progress"]
    assert early_prog["after_numerator"] == 3
    assert early_prog["after_denominator"] == 3
    assert early_prog["status"] == "too_early_to_assess"
    assert early_prog["status_label"] == "För tidigt att bedöma"

    # Add 7 more post-session calls (5 passed, 2 failed) -> 8/10 after vs 4/10 before = +40.0 pp!
    for i in range(3, 10):
        _seed_call(
            cstore,
            f"after_{i}",
            occurred_at=f"2026-03-{14 + i}T10:00:00Z",
            owner=True,
            timeframe=(i < 8),
        )
    full_prog = client.get(f"/coaching/plans/{pid}/progress").json()["progress"]
    assert full_prog["before_numerator"] == 4
    assert full_prog["before_denominator"] == 10
    assert full_prog["after_numerator"] == 8
    assert full_prog["after_denominator"] == 10
    assert full_prog["delta_pp"] == 40.0
    assert full_prog["status"] == "in_progress"  # target 0.9 not yet reached
    assert len(full_prog["positive_examples"]) >= 1
    assert len(full_prog["development_examples"]) >= 1
    excl_reasons = {e["call_id"]: e["reason"] for e in full_prog["exclusions"]}
    assert excl_reasons["excl_wrong_type"] == "wrong_call_type"
    assert excl_reasons["excl_unverified"] == "unverified_agent_assignment"
    assert excl_reasons["excl_unknown_role"] == "unknown_speaker_role"
    assert excl_reasons["excl_cut"] == "uncertain_ending:recording_cut"
    assert excl_reasons["excl_dup"] == "duplicate_call"

    # Plan review (continue) with optimistic locking & idempotency
    rev_res = client.post(
        f"/coaching/plans/{pid}/reviews",
        json={
            "expected_revision": 2,
            "decision": "continue",
            "rationale": "Stark uppgång (+40 %-enheter) mot 9/10-målet.",
            "reviewer_id": "coach_anna",
        },
        headers={"Idempotency-Key": "plan-rev-1"},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["plan"]["revision"] == 3

    # Deleting a baseline call marks comparison stale & recalculates without resurrection
    del_res = client.delete("/calls/before_0")
    assert del_res.status_code == 200
    after_del = client.get(f"/coaching/plans/{pid}/progress").json()["progress"]
    assert after_del["comparison_stale"] is True
    assert "underlying_call_deleted" in after_del["stale_reasons"]
    assert after_del["before_denominator"] == 9
    assert "before_0" not in after_del["before_call_ids"]

    # Repeating/resuming purge is idempotent and never resurrects deleted call
    cstore2: SQLiteCoachingStore = client.app.state.coaching_store  # type: ignore[union-attr]
    cstore2.purge_call_references("before_0")
    after_resume = client.get(f"/coaching/plans/{pid}/progress").json()["progress"]
    assert "before_0" not in after_resume["before_call_ids"]
    assert client.get("/calls/before_0").status_code == 404


def _fas04_client(
    tmp_path, monkeypatch, *, operator_id: str = ""
) -> tuple[TestClient, dict[str, str]]:
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SENTIMENT_API_KEY", "secret-key")
    if operator_id:
        monkeypatch.setenv("SENTIMENT_OPERATOR_ID", operator_id)
    else:
        monkeypatch.delenv("SENTIMENT_OPERATOR_ID", raising=False)
    get_api_settings.cache_clear()
    return TestClient(create_app()), {"X-API-Key": "secret-key"}


def test_fas04_server_actor_overrides_declared_reviewer(tmp_path, monkeypatch) -> None:
    """COACH-03: body reviewer_id cannot impersonate the configured operator."""
    client, headers = _fas04_client(tmp_path, monkeypatch, operator_id="coach_anna")
    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]
    saved = _seed_call(cstore, "call_actor_1", owner=True, timeframe=False)
    asm_id = saved["assessment_revisions"][0]["assessment_id"]
    res = client.post(
        f"/assessments/{asm_id}/reviews",
        json={
            "expected_revision": 1,
            "target_type": "criterion",
            "target_id": "ownership",
            "action": "modify",
            "new_decision": "not_evaluable",
            "reason": "Bristande underlag.",
            "reviewer_id": "mallory",
        },
        headers={**headers, "Idempotency-Key": "actor-override-1"},
    )
    assert res.status_code == 200, res.text
    review = res.json()["review"]
    assert review["reviewer_id"] == "coach_anna"
    assert review["actor_source"] == "server_configured"


def test_fas04_self_review_and_self_plan_blocked(tmp_path, monkeypatch) -> None:
    """COACH-03: the assessed agent cannot review self or create own plan."""
    client, headers = _fas04_client(tmp_path, monkeypatch, operator_id="agent_sara")
    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]
    saved = _seed_call(cstore, "call_self_1", owner=True, timeframe=False)
    asm_id = saved["assessment_revisions"][0]["assessment_id"]
    res = client.post(
        f"/assessments/{asm_id}/reviews",
        json={
            "expected_revision": 1,
            "target_type": "overall",
            "target_id": "overall",
            "action": "accept",
            "new_decision": "passed",
            "reason": "Egen bedömning.",
            "reviewer_id": "agent_sara",
        },
        headers={**headers, "Idempotency-Key": "self-review-1"},
    )
    assert res.status_code == 422

    plan_res = client.post(
        "/coaching/plans",
        json={
            "agent_id": "agent_sara",
            "behavior": "pending_owner_and_timeframe",
            "baseline_start": "2026-03-01T00:00:00Z",
            "baseline_end": "2026-03-10T00:00:00Z",
            "target_rate": 0.9,
            "exercise": "Övning",
            "follow_up_date": "2026-03-25T00:00:00Z",
            "created_by": "agent_sara",
        },
        headers={**headers, "Idempotency-Key": "self-plan-1"},
    )
    assert plan_res.status_code == 422


def test_fas04_reassignment_marks_both_agents_plans_stale(tmp_path, monkeypatch) -> None:
    """COACH-07: changing agent invalidates comparisons for both agents."""
    client, headers = _fas04_client(tmp_path, monkeypatch, operator_id="coach_anna")
    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]
    saved = _seed_call(cstore, "call_reassign_1", owner=True, timeframe=True)
    coach_store: SQLiteCoachingStore = client.app.state.coaching_store  # type: ignore[union-attr]

    def _mk_plan(agent: str, key: str) -> str:
        res = client.post(
            "/coaching/plans",
            json={
                "agent_id": agent,
                "behavior": "pending_owner_and_timeframe",
                "baseline_start": "2026-03-01T00:00:00Z",
                "baseline_end": "2026-03-10T00:00:00Z",
                "target_rate": 0.9,
                "exercise": "Övning",
                "follow_up_date": "2026-03-25T00:00:00Z",
                "created_by": "coach_anna",
            },
            headers={**headers, "Idempotency-Key": key},
        )
        assert res.status_code == 200, res.text
        return res.json()["plan"]["plan_id"]

    plan_old = _mk_plan("agent_sara", "reassign-plan-old")
    plan_new = _mk_plan("agent_olle", "reassign-plan-new")
    current_rev = int((cstore.get(saved["id"]) or {})["revision"])
    patched = client.patch(
        f"/calls/{saved['id']}/assignment",
        json={
            "agent_id": "agent_olle",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "expected_revision": current_rev,
        },
        headers=headers,
    )
    assert patched.status_code == 200, patched.text
    for pid in (plan_old, plan_new):
        plan = coach_store.get_plan(pid)
        assert plan is not None
        assert plan["comparison_stale"] is True
        assert "agent_reassigned" in plan["stale_reasons"]


def test_fas04_delete_tombstone_survives_crash_between_writes(tmp_path, monkeypatch) -> None:
    """COACH-08: tombstone written first keeps call invisible after crash."""
    client, headers = _fas04_client(tmp_path, monkeypatch, operator_id="coach_anna")
    cstore: CallStore = client.app.state.call_store  # type: ignore[union-attr]
    saved = _seed_call(cstore, "call_crash_1", owner=True, timeframe=True)
    call_id = saved["id"]

    real_delete = cstore.delete

    def _crashing_delete(cid: str) -> bool:
        raise OSError("simulated crash between writes")

    monkeypatch.setattr(cstore, "delete", _crashing_delete)
    with pytest.raises(OSError, match="simulated crash"):
        client.delete(f"/calls/{call_id}", headers=headers)
    monkeypatch.setattr(cstore, "delete", real_delete)

    coach_store: SQLiteCoachingStore = client.app.state.coaching_store  # type: ignore[union-attr]
    assert call_id in coach_store.list_deleted_call_ids()
    # Call file still exists (crash), but assessment stays invisible.
    assert cstore.get(call_id) is not None
    assert client.get(f"/calls/{call_id}/assessment", headers=headers).status_code == 404

    # Retry finishes the cascade idempotently.
    retried = client.delete(f"/calls/{call_id}", headers=headers)
    assert retried.status_code == 200
    assert cstore.get(call_id) is None
