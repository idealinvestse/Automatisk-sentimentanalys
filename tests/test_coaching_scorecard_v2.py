"""Tests for PR 08: coaching_support_v2 scorecard, coverage math, critical obligations, and immutable review overlay."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.call_store import CallStore, RevisionConflictError
from src.compliance_qa import QAScorer, load_scorecard
from src.core.assessment_review import build_assessment_revision
from src.customers import clamp_execution_policy
from src.pipeline import CallAnalysisPipeline


def test_coaching_support_v2_scorecard_weights_and_opt_in_routing() -> None:
    card = load_scorecard("coaching_support_v2")
    assert card["version"] == "2.0"
    assert card["min_coverage_threshold"] == 0.80

    criteria = card["criteria"]
    assert len(criteria) == 9
    assert sum(c["weight"] for c in criteria) == 100
    assert len({c["scoring_dimension"] for c in criteria}) == 9

    # Default callcenter/support continue to use standard_support_v1
    assert clamp_execution_policy(None, requested_profile="callcenter").qa_scorecard == (
        "standard_support_v1"
    )
    assert clamp_execution_policy(None, requested_profile="support").qa_scorecard == (
        "standard_support_v1"
    )
    assert clamp_execution_policy(None, requested_profile="coaching_support_v2").qa_scorecard == (
        "coaching_support_v2"
    )

    pipe_default = CallAnalysisPipeline(profile="support")
    # Fas 02: explicit v2 now requires an approved active rollout.
    from src.coaching_rollout import CoachingV2RolloutConfig

    pipe_v2 = CallAnalysisPipeline(
        profile="coaching_support_v2",
        coaching_v2_config=CoachingV2RolloutConfig(
            mode="active",
            approved_profiles=["coaching_support_v2"],
            decision_record_ref="decision:test-scorecard-v2",
        ),
    )
    assert pipe_default.qa_scorecard == "standard_support_v1"
    assert pipe_v2.qa_scorecard == "coaching_support_v2"


def test_exact_worked_math_example_100_20_30_40_and_zero_denominator() -> None:
    # Worked example from PR 08 plan:
    # total weight = 100, proven not_applicable = 20, missing (not_evaluable) = 30,
    # evaluable weight = 50, earned weighted points = 40 -> partial_qa_score = 80.0 at 62.5% coverage.
    synthetic_card = {
        "name": "Math_Verify_v2",
        "version": "2.0",
        "assessment_method_version": "qa_coaching_support_v2",
        "overall_pass_threshold": 75,
        "min_coverage_threshold": 0.80,
        "criteria": [
            {
                "id": "opening",
                "weight": 20,
                "scoring_dimension": "opening",
                "evaluation_mode": "opening_v2",
                "detection_method": "rule-based",
                "keywords": ["hej"],
            },
            {
                "id": "listening",
                "weight": 20,
                "scoring_dimension": "listening",
                "evaluation_mode": "control_listening_v2",
                "detection_method": "rule-based",
            },
            {
                "id": "clarity",
                "weight": 10,
                "scoring_dimension": "clarity",
                "evaluation_mode": "clarity_v2",
                "detection_method": "rule-based",
            },
            {
                "id": "empathy",
                "weight": 20,
                "scoring_dimension": "empathy",
                "evaluation_mode": "empathy_v2",
                "detection_method": "rule-based",
            },
            {
                "id": "needs_discovery",
                "weight": 30,
                "scoring_dimension": "needs_discovery",
                "evaluation_mode": "control_needs_discovery_v2",
                "detection_method": "rule-based",
            },
        ],
    }

    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    segs = [
        {
            "speaker": "SPEAKER_01",
            "text": "Kan du uppdatera mitt ärende?",
            "start": 0.0,
            "end": 3.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Hej! Jag har uppdaterat ärendet direkt åt dig.",
            "start": 3.5,
            "end": 6.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Tyvärr vet inte när bekräftelsen kommer.",
            "start": 6.5,
            "end": 9.0,
        },
    ]
    # Empathy -> not_applicable (20); clarity -> failed (0/10);
    # opening (20/20) + listening (20/20) = 40 earned out of 50 evaluable;
    # needs_discovery forced to unknown applicability -> not_evaluable (30).
    qa = QAScorer(scorecard=synthetic_card).score_conversation(
        segs,
        role_map=role_map,
        local_signals={
            "agent_performance": {
                "agent": {"metrics_v2": {"empathy": {"status": "not_applicable"}}}
            },
        },
        call_metadata={"unknown_applicability_criteria": ["needs_discovery"]},
    )
    assert qa.coverage == 0.625
    assert qa.partial_qa_score == 80.0
    assert qa.overall_qa_score is None
    assert qa.final_grade_available is False
    assert qa.passed is None
    assert qa.status == "not_evaluable"
    assert qa.not_evaluable_reason == "insufficient_coverage"
    assert qa.approval_blocked is True

    # Unknown applicability MUST emit not_evaluable (never not_applicable)
    nd_crit = next(c for c in qa.criteria_results if c.id == "needs_discovery")
    assert nd_crit.status == "not_evaluable"
    assert nd_crit.id not in qa.not_applicable_criteria

    # Zero denominator: all criteria proven not_applicable -> coverage is None
    all_na_card = {
        "name": "Zero_Denom_v2",
        "version": "2.0",
        "min_coverage_threshold": 0.80,
        "criteria": [
            {
                "id": "empathy",
                "weight": 50,
                "scoring_dimension": "empathy",
                "evaluation_mode": "empathy_v2",
                "detection_method": "rule-based",
            },
            {
                "id": "ownership",
                "weight": 50,
                "scoring_dimension": "ownership",
                "evaluation_mode": "control_ownership_v2",
                "detection_method": "rule-based",
            },
        ],
    }
    qa_zero = QAScorer(scorecard=all_na_card).score_conversation(
        [
            {"speaker": "customer", "text": "Jag vill ändra min adress.", "start": 0.0, "end": 2.0},
            {
                "speaker": "agent",
                "text": "Jag har uppdaterat din adress.",
                "start": 2.5,
                "end": 4.0,
            },
            {"speaker": "customer", "text": "Den stämmer nu.", "start": 4.5, "end": 6.0},
        ],
        role_map=None,
        local_signals={
            "agent_performance": {
                "agent": {"metrics_v2": {"empathy": {"status": "not_applicable"}}}
            },
        },
    )
    assert qa_zero.coverage is None
    assert qa_zero.overall_qa_score is None
    assert qa_zero.final_grade_available is False


def test_no_double_deduction_for_repeated_question_loop_k22() -> None:
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    segs_k22 = [
        {
            "speaker": "SPEAKER_01",
            "text": "Jag har redan startat om två gånger.",
            "start": 0.0,
            "end": 3.0,
        },
        {"speaker": "SPEAKER_00", "text": "Hej! Har du startat om?", "start": 3.5, "end": 5.0},
        {"speaker": "SPEAKER_01", "text": "Ja, två gånger som jag sa.", "start": 5.5, "end": 8.0},
        {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 8.5, "end": 10.0},
    ]
    qa = QAScorer(scorecard_path="coaching_support_v2").score_conversation(
        segs_k22, role_map=role_map
    )
    by_id = {c.id: c for c in qa.criteria_results}
    assert by_id["needs_discovery"].status == "failed"
    assert "repeated_question_loop" in by_id["needs_discovery"].deduction_keys
    # Neither listening nor conversation_control may double-deduct for repeated_question_loop
    assert by_id["listening"].status != "failed"
    assert by_id["conversation_control"].status != "failed"
    all_deductions = [k for c in qa.criteria_results for k in c.deduction_keys]
    assert all_deductions.count("repeated_question_loop") == 1


def test_critical_obligations_and_no_ungrounded_crm_or_fcr_claims() -> None:
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    # High empathy + passed closing CANNOT hide prohibited guarantee failure
    segs_bad_guarantee = [
        {
            "speaker": "SPEAKER_01",
            "text": "Min faktura är fel, jag är frustrerad.",
            "start": 0.0,
            "end": 3.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Hej! Jag förstår och beklagar verkligen besväret. Samtalet spelas in.",
            "start": 3.5,
            "end": 6.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Jag lovar 100% att du får pengarna direkt. Jag dokumenterar ärendet.",
            "start": 6.5,
            "end": 9.0,
        },
        {
            "speaker": "SPEAKER_01",
            "text": "Nu fungerar det, jag är inne.",
            "start": 9.5,
            "end": 12.0,
        },
        {"speaker": "SPEAKER_00", "text": "Bra! Finns det något mer?", "start": 12.5, "end": 14.0},
        {"speaker": "SPEAKER_01", "text": "Nej tack.", "start": 14.5, "end": 16.0},
    ]
    qa_fail = QAScorer(scorecard_path="coaching_support_v2").score_conversation(
        segs_bad_guarantee,
        role_map=role_map,
        call_metadata={"script_requires_recording_disclosure": True},
    )
    assert qa_fail.critical_status == "failed"
    assert qa_fail.passed is False
    assert qa_fail.status == "failed"
    assert qa_fail.risk_level == "critical"
    assert qa_fail.approval_blocked is True
    assert "critical_failed:no_prohibited_guarantee" in qa_fail.approval_block_reasons
    # Transcript alone NEVER proves CRM, kept promises, or actual FCR
    assert qa_fail.crm_documentation_verified is False
    assert qa_fail.promises_kept_verified is False
    assert qa_fail.actual_fcr_verified is False

    # Missing mandatory evidence (missing_opening when recording_disclosure is required) blocks pass
    segs_missing_open = [
        {
            "speaker": "SPEAKER_01",
            "text": "Jag är nöjd, nu fungerar det.",
            "start": 0.0,
            "end": 3.0,
            "properties": {"missing_opening": True},
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Vad bra, då avslutar vi. Finns det något mer?",
            "start": 3.5,
            "end": 6.0,
        },
        {"speaker": "SPEAKER_01", "text": "Nej tack.", "start": 6.5, "end": 8.0},
    ]
    qa_blocked = QAScorer(scorecard_path="coaching_support_v2").score_conversation(
        segs_missing_open,
        role_map=role_map,
        call_metadata={"script_requires_recording_disclosure": True},
    )
    assert qa_blocked.critical_status == "not_evaluable"
    assert qa_blocked.approval_blocked is True
    assert qa_blocked.passed is not True
    assert "critical_not_evaluable:recording_disclosure" in qa_blocked.approval_block_reasons


def test_immutable_assessment_revisions_and_coach_review_overlay(tmp_path) -> None:
    store = CallStore(tmp_path)
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    segs = [
        {"speaker": "SPEAKER_01", "text": "Jag kan inte logga in.", "start": 0.0, "end": 3.0},
        {"speaker": "SPEAKER_00", "text": "Hej! Prova att logga in nu.", "start": 3.5, "end": 6.0},
        {
            "speaker": "SPEAKER_01",
            "text": "Nu fungerar det, jag är inne.",
            "start": 6.5,
            "end": 9.0,
        },
        {"speaker": "SPEAKER_00", "text": "Finns det något mer?", "start": 9.5, "end": 11.0},
        {"speaker": "SPEAKER_01", "text": "Nej tack.", "start": 11.5, "end": 13.0},
    ]
    qa_r1 = QAScorer(scorecard_path="coaching_support_v2").score_conversation(
        segs, role_map=role_map
    )

    saved_r1 = store.save(
        "call_pr08_1",
        {
            "status": "completed",
            "transcript": {"segments": segs},
            "report": {
                "results": {
                    "qa": qa_r1.model_dump(),
                    "llm": {"meta": {"model": "stub-mistral", "prompt_version": "v2"}},
                }
            },
        },
    )
    assert saved_r1["revision"] == 1
    revs_r1 = saved_r1["assessment_revisions"]
    assert len(revs_r1) == 1
    asm1 = build_assessment_revision(
        call_id="call_pr08_1",
        report_revision=1,
        qa_result=qa_r1.model_dump(),
        model_id="stub-mistral",
        prompt_version="v2",
    )
    assert revs_r1[0]["assessment_id"] == asm1.assessment_id
    with pytest.raises(ValidationError):
        # AssessmentRevision must be immutable (frozen)
        asm1.status = "passed"  # type: ignore[misc]

    # Record a coach review overlay against r1
    rev_out = store.record_coach_review(
        "call_pr08_1",
        expected_revision=1,
        assessment_id=asm1.assessment_id,
        target_type="criterion",
        target_id="clarity",
        action="modify",
        new_decision="failed",
        reason="Saknade muntlig bekräftelse av nästa inloggningssäkerhet.",
        reviewer_id="coach_anna",
    )
    assert rev_out is not None
    assert rev_out["review"]["original_decision"] == "passed"
    assert rev_out["review"]["new_decision"] == "failed"
    state_r1 = store.get_assessment_state("call_pr08_1")
    assert state_r1 is not None
    assert len(state_r1["active_reviews"]) == 1
    assert state_r1["has_stale_reviews"] is False
    assert state_r1["effective_decisions"]["clarity"]["effective_decision"] == "failed"
    assert state_r1["effective_decisions"]["clarity"]["original_decision"] == "passed"

    # Re-analyze call -> new AssessmentRevision at revision 3; old review becomes stale & is NEVER silently reused
    qa_r2 = QAScorer(scorecard_path="coaching_support_v2").score_conversation(
        segs, role_map=role_map
    )
    saved_r2 = store.save(
        "call_pr08_1",
        {
            "status": "completed",
            "report": {
                "results": {
                    "qa": qa_r2.model_dump(),
                    "llm": {"meta": {"model": "stub-mistral-v2", "prompt_version": "v3"}},
                }
            },
        },
    )
    assert saved_r2["revision"] == 3
    assert len(saved_r2["assessment_revisions"]) == 2
    state_r2 = store.get_assessment_state("call_pr08_1")
    assert state_r2 is not None
    assert state_r2["current_revision"]["report_revision"] == 3
    assert state_r2["active_reviews"] == []
    assert len(state_r2["stale_reviews"]) == 1
    assert state_r2["has_stale_reviews"] is True
    assert state_r2["effective_decisions"]["clarity"]["effective_decision"] == "passed"
    assert state_r2["effective_decisions"]["clarity"]["reviewed"] is False

    # Stale expected_revision or stale assessment_id is rejected
    with pytest.raises(RevisionConflictError):
        store.record_coach_review(
            "call_pr08_1",
            expected_revision=3,
            assessment_id=asm1.assessment_id,
            target_type="criterion",
            target_id="clarity",
            action="accept",
            new_decision="passed",
            reason="Stale id test",
            reviewer_id="coach_anna",
        )
