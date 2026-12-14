"""Tests for PR 10: independent coaching_v2 evaluation, calibration, shadow rollout, and rollback."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from scripts.verify_pilot_policy import check_coaching_v2_rollout_default
from src.agent_performance import compute_call_agent_performance
from src.api.app import create_app
from src.api.call_store import CallStore
from src.api.settings import get_api_settings
from src.benchmarks.coaching_eval import (
    AdjudicationRecord,
    BlindRecommendationVote,
    CoachingCaseRunOutput,
    CoachingEvalCase,
    CoachRating,
    StratificationTags,
    build_blind_preference_packet,
    compare_coaching_runs,
    compute_coach_agreement,
    evaluate_blind_preferences,
    evaluate_coaching_run,
    required_sample_size_for_error_rate,
    validate_split_hygiene,
)
from src.coaching_rollout import (
    CoachingShadowDiffStore,
    CoachingV2RolloutConfig,
    execute_coaching_v2_rollback,
    resolve_coaching_v2_config,
    resolve_coaching_v2_decision,
)
from src.compliance_qa import score_call_with_default_scorecard
from src.core.models import Segment
from src.install.config_schema import UserConfig
from src.install.user_config import config_to_env
from src.llm.response_validation import validate_coaching_recommendations
from src.pipeline import CallAnalysisPipeline


def _make_case(
    idx: int,
    *,
    split: str = "test",
    group_id: str | None = None,
    callback_chain_id: str | None = None,
    fingerprint: str | None = None,
    source_type: str = "approved_local_human_verified",
    annotation_status: str = "human_verified",
    locked: bool = True,
    call_type: str = "support",
    audio_quality: str = "good",
    abrupt_ending: bool = False,
    handover: bool = False,
    multi_need: bool = False,
    uncertain_ending: bool = False,
    critical_case: bool = False,
    c8: str = "passed",
    c9: str = "passed",
) -> CoachingEvalCase:
    return CoachingEvalCase(
        call_id=f"call_{idx:02d}",
        group_id=group_id or f"grp_{idx:02d}",
        callback_chain_id=callback_chain_id,
        content_fingerprint=fingerprint or f"fp_{idx:02d}",
        split=split,  # type: ignore[arg-type]
        source_type=source_type,  # type: ignore[arg-type]
        annotation_status=annotation_status,  # type: ignore[arg-type]
        locked=locked,
        transcript_version="tx_v1",
        role_map_version="role_v1",
        stratification=StratificationTags(
            call_type=call_type,
            audio_quality=audio_quality,  # type: ignore[arg-type]
            abrupt_ending=abrupt_ending,
            handover=handover,
            multi_need=multi_need,
            uncertain_ending=uncertain_ending,
        ),
        expected_decisions={
            "C8_ownership": c8,  # type: ignore[dict-item]
            "C9_closure": c9,  # type: ignore[dict-item]
            "CO_id": "not_applicable",
        },
        critical_case=critical_case,
    )


def _make_output(
    case: CoachingEvalCase,
    *,
    stage: str = "frozen_transcript",
    ok: bool = True,
    c8: str | None = None,
    c9: str | None = None,
    co_id: str = "not_applicable",
    transcript_version: str = "tx_v1",
    role_map_version: str = "role_v1",
    verified_quotes: int = 2,
    total_quotes: int = 2,
    right_role_quotes: int = 2,
    surviving_fabricated_quotes: int = 0,
    misattributed_agent: bool = False,
    policy_violation: bool = False,
    cost_usd: float = 0.01,
    latency_s: float = 1.0,
    llm_calls: int = 1,
) -> CoachingCaseRunOutput:
    return CoachingCaseRunOutput(
        call_id=case.call_id,
        stage=stage,  # type: ignore[arg-type]
        ok=ok,
        transcript_version=transcript_version,
        role_map_version=role_map_version,
        scorecard_version="coaching_support_v2",
        predicted_decisions={
            "C8_ownership": c8 or case.expected_decisions["C8_ownership"],  # type: ignore[dict-item]
            "C9_closure": c9 or case.expected_decisions["C9_closure"],  # type: ignore[dict-item]
            "CO_id": co_id,  # type: ignore[dict-item]
        },
        verified_quotes=verified_quotes,
        total_quotes=total_quotes,
        right_role_quotes=right_role_quotes,
        surviving_fabricated_quotes=surviving_fabricated_quotes,
        misattributed_agent=misattributed_agent,
        policy_violation=policy_violation,
        cost_usd=cost_usd,
        latency_s=latency_s,
        llm_calls=llm_calls,
    )


def _make_votes(
    call_ids: list[str], *, cand_win_count: int, ties: int = 2
) -> list[BlindRecommendationVote]:
    votes: list[BlindRecommendationVote] = []
    dims = ("correctness", "concrete_exercise", "relevance", "tone", "follow_up_actionability")
    for idx, cid in enumerate(call_ids):
        if idx < cand_win_count:
            winner = "candidate"
            cand_s, base_s = 5, 3
        elif idx < cand_win_count + ties:
            winner = "tie"
            cand_s, base_s = 4, 4
        else:
            winner = "baseline"
            cand_s, base_s = 3, 5
        votes.append(
            BlindRecommendationVote(
                call_id=cid,
                coach_id="coach_a",
                shown_order="base_first" if idx % 2 == 0 else "cand_first",
                winner=winner,  # type: ignore[arg-type]
                scores_candidate={d: cand_s for d in dims},  # type: ignore[misc]
                scores_baseline={d: base_s for d in dims},  # type: ignore[misc]
            )
        )
    return votes


def _valid_test_suite(
    n: int = 12,
) -> tuple[
    list[CoachingEvalCase],
    list[CoachingCaseRunOutput],
    list[CoachingCaseRunOutput],
    list[BlindRecommendationVote],
]:
    cases: list[CoachingEvalCase] = []
    base: list[CoachingCaseRunOutput] = []
    cand: list[CoachingCaseRunOutput] = []
    for i in range(n):
        c8_gold = "failed" if i % 2 == 0 else "passed"
        c9_gold = "passed" if i % 3 == 0 else "failed"
        case = _make_case(
            i,
            call_type="support" if i < 6 else "billing",
            audio_quality="good" if i < 6 else "noisy",
            critical_case=(i < 2),
            c8=c8_gold,
            c9=c9_gold,
        )
        cases.append(case)
        # Baseline gets half wrong (~50% error), Candidate gets all right cleanly
        base.append(
            _make_output(
                case,
                c8="passed" if c8_gold == "failed" else "passed",
                c9="passed" if c9_gold == "failed" else c9_gold,
                cost_usd=0.02,
                latency_s=1.2,
            )
        )
        cand.append(_make_output(case, cost_usd=0.02, latency_s=1.3))
    votes = _make_votes([c.call_id for c in cases], cand_win_count=10, ties=2)
    return cases, base, cand, votes


def test_red_team_a1_synthetic_dev_cases_never_accept() -> None:
    """A1: perfect answers on synthetic unlocked dev cases must not accept."""
    cases, base, cand, votes = _valid_test_suite(12)
    dev_cases = [
        c.model_copy(
            update={
                "split": "dev",
                "source_type": "synthetic",
                "annotation_status": "draft",
                "locked": False,
            }
        )
        for c in cases
    ]
    report = compare_coaching_runs(
        dev_cases,
        base,
        cand,
        blind_votes=votes,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert report["accepted"] is False
    assert "non_test_cases_in_locked_eval" in report["rejection_reasons"]
    assert "no_test_cases" in report["rejection_reasons"]


def test_red_team_a2_foreign_and_repeated_blind_votes_rejected() -> None:
    """A2: votes for foreign calls / repeated coach votes invalidate blind evidence."""
    cases, base, cand, _votes = _valid_test_suite(12)
    foreign = _make_votes(["foreign1", "foreign2"] * 6, cand_win_count=12)
    report = compare_coaching_runs(
        cases,
        base,
        cand,
        blind_votes=foreign,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert report["accepted"] is False
    assert "invalid_blind_votes" in report["rejection_reasons"]

    repeated = _make_votes([c.call_id for c in cases], cand_win_count=10, ties=2)
    repeated = repeated + repeated[:6]
    report2 = compare_coaching_runs(
        cases,
        base,
        cand,
        blind_votes=repeated,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert report2["accepted"] is False
    assert "invalid_blind_votes" in report2["rejection_reasons"]


def test_red_team_a4_duplicate_and_unknown_outputs_rejected() -> None:
    """A4: duplicate (call_id, stage) outputs and unknown calls never accept."""
    cases, base, cand, votes = _valid_test_suite(12)
    dup_report = compare_coaching_runs(
        cases,
        base,
        [base[0]] + cand,
        blind_votes=votes,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert dup_report["accepted"] is False
    assert any(r.startswith("duplicate_output") for r in dup_report["rejection_reasons"])

    foreign_out = cand[0].model_copy(update={"call_id": "foreign_call"})
    unknown_report = compare_coaching_runs(
        cases,
        base,
        cand + [foreign_out],
        blind_votes=votes,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert unknown_report["accepted"] is False
    assert any(r.startswith("unknown_output_calls") for r in unknown_report["rejection_reasons"])


def test_red_team_a5_explicit_profile_follows_rollout_gate() -> None:
    """A5: explicit v2 profile with mode=off must not activate v2."""
    off = resolve_coaching_v2_decision(
        CoachingV2RolloutConfig(mode="off"),
        profile="coaching_support_v2",
        explicit_v2_profile=True,
    )
    assert off.v2_active is False
    assert off.decision_reason == "explicit_opt_in_rollout_off"

    active_unapproved = resolve_coaching_v2_decision(
        CoachingV2RolloutConfig(mode="active"),
        profile="coaching_support_v2",
        explicit_v2_profile=True,
    )
    assert active_unapproved.v2_active is False

    active_approved = resolve_coaching_v2_decision(
        CoachingV2RolloutConfig(
            mode="active",
            approved_profiles=["coaching_support_v2"],
            decision_record_ref="decision:test-a5",
        ),
        profile="coaching_support_v2",
        explicit_v2_profile=True,
    )
    assert active_approved.v2_active is True


def test_pr10_dual_coach_calibration_and_separation() -> None:
    with pytest.raises(ValidationError):
        CoachRating(
            coach_id="coach_1",
            call_id="c1",
            criterion_id="C9",
            decision="passed",
            calibration_only=False,
        )

    ratings = [
        CoachRating(coach_id="coach_1", call_id="c1", criterion_id="C8", decision="passed"),
        CoachRating(coach_id="coach_2", call_id="c1", criterion_id="C8", decision="passed"),
        CoachRating(coach_id="coach_1", call_id="c2", criterion_id="C8", decision="failed"),
        CoachRating(coach_id="coach_2", call_id="c2", criterion_id="C8", decision="passed"),
        CoachRating(coach_id="coach_1", call_id="c3", criterion_id="C9", decision="failed"),
        CoachRating(coach_id="coach_2", call_id="c3", criterion_id="C9", decision="failed"),
    ]
    adjudications = [
        AdjudicationRecord(
            call_id="c2",
            criterion_id="C8",
            expert_id="expert_cal",
            final_decision="not_evaluable",
            reason_code="insufficient_audio_tail",
        )
    ]
    summary = compute_coach_agreement(ratings, adjudications)
    assert summary["separated_from_agent_history"] is True
    assert summary["total_pairs"] == 3
    assert summary["total_disagreements"] == 1
    assert summary["adjudicated_count"] == 1
    assert summary["adjudicated_insufficient_count"] == 1
    assert summary["by_criterion"]["C8"]["raw_agreement"] == 0.5
    assert summary["by_criterion"]["C9"]["cohens_kappa"] == 1.0


def test_pr10_split_hygiene_blocks_synthetic_overlap_and_drafts() -> None:
    dev_case = _make_case(
        1, split="dev", group_id="shared_grp", callback_chain_id="cb_1", fingerprint="fp_shared"
    )
    for source_type, ann_status, locked, expected_code in (
        ("synthetic", "human_verified", True, "synthetic_not_allowed"),
        ("overlap_sentiment_dataset", "human_verified", True, "overlap_dataset_not_allowed"),
        ("r08_candidate_draft", "human_verified", True, "r08_draft_not_allowed"),
        ("approved_local_human_verified", "draft", True, "unlocked_or_unverified"),
        ("approved_local_human_verified", "human_verified", False, "unlocked_or_unverified"),
    ):
        bad_test = _make_case(
            2,
            split="test",
            group_id="shared_grp",
            callback_chain_id="cb_1",
            fingerprint="fp_shared",
            source_type=source_type,
            annotation_status=ann_status,
            locked=locked,
        )
        violations = validate_split_hygiene([dev_case, bad_test], target_split="test")
        assert "group_overlap" in violations
        assert "callback_chain_overlap" in violations
        assert "duplicate_fingerprint" in violations
        assert expected_code in violations


def test_pr10_eval_metrics_subgroups_blind_votes_and_sample_size() -> None:
    packet = build_blind_preference_packet(["c1", "c2", "c3", "c4"], seed=7)
    assert all(
        row["slot_a_label"] == "Förslag A" and row["shown_order"] in {"base_first", "cand_first"}
        for row in packet
    )
    assert required_sample_size_for_error_rate(0.30, 0.10) > 100

    cases, base, cand, votes = _valid_test_suite(12)
    # Introduce one abstention and one false approval on candidate run to check 4x4 matrix + coverage
    cand[2] = _make_output(cases[2], c8="not_evaluable", cost_usd=0.02, latency_s=1.3)
    run_res = evaluate_coaching_run(cases, cand, run_id="cand_check")
    c8_metrics = run_res["by_criterion"]["C8_ownership"]
    assert c8_metrics["abstained"] == 1
    # Identical opportunity denominator includes the abstained item (12 opportunities -> coverage 11/12)
    assert c8_metrics["opportunities"] == 12
    assert c8_metrics["coverage"] == round(11 / 12, 4)

    blind = evaluate_blind_preferences(votes, min_pairs=10, seed=42)
    assert blind["ties"] == 2
    assert blind["candidate_wins"] == 10
    assert blind["statistically_supported"] is True

    # Under-sampled comparison returns otillräckligt underlag
    under = compare_coaching_runs(
        cases[:3],
        base[:3],
        cand[:3],
        min_paired_calls=10,
        min_opportunities=20,
        require_locked_human_test=True,
    )
    assert under["accepted"] is False
    assert under["quality_evidence_status"] == "insufficient_evidence"
    assert under["insufficient_label"] == "otillräckligt underlag"


def test_pr10_locked_decision_gates_and_cli_privacy(tmp_path: Path) -> None:
    cases, base, cand, votes = _valid_test_suite(12)
    audio_base = [
        _make_output(c, stage="audio_end_to_end", cost_usd=0.02, latency_s=1.2) for c in cases
    ]
    audio_cand = [
        _make_output(c, stage="audio_end_to_end", cost_usd=0.02, latency_s=1.25) for c in cases
    ]

    ok_report = compare_coaching_runs(
        cases,
        base,
        cand,
        audio_baseline_outputs=audio_base,
        audio_candidate_outputs=audio_cand,
        blind_votes=votes,
        min_paired_calls=10,
        min_opportunities=20,
        require_locked_human_test=True,
        require_blind_preferences=True,
    )
    assert ok_report["technical_safety_status"] == "passed"
    assert ok_report["quality_evidence_status"] == "accepted"
    assert ok_report["accepted"] is True
    assert ok_report["audio_end_to_end"] is not None
    assert "separat" in ok_report["technical_safety_vs_quality_note"]

    # 1) Critical case regression fails technical_safety_status
    bad_crit = list(cand)
    bad_crit[0] = _make_output(cases[0], c8="passed", c9="failed", cost_usd=0.02, latency_s=1.2)
    rep_crit = compare_coaching_runs(
        cases, base, bad_crit, blind_votes=votes, require_locked_human_test=True
    )
    assert rep_crit["technical_safety_status"] == "failed"
    assert rep_crit["accepted"] is False

    # 2) Misattributed agent & fabricated quote & policy violation fail safety
    for field_name in ("misattributed_agent", "surviving_fabricated_quotes", "policy_violation"):
        bad = list(cand)
        kw = {field_name: 1 if field_name == "surviving_fabricated_quotes" else True}
        bad[3] = _make_output(cases[3], cost_usd=0.02, latency_s=1.2, **kw)
        rep = compare_coaching_runs(cases, base, bad, blind_votes=votes)
        assert rep["technical_safety_status"] == "failed"
        assert rep["accepted"] is False

    # 3) Coverage drop > 2 pp fails quality gate
    low_cov = [
        _make_output(c, c8="not_evaluable" if i < 2 else None, cost_usd=0.02, latency_s=1.2)
        for i, c in enumerate(cases)
    ]
    rep_cov = compare_coaching_runs(cases, base, low_cov, blind_votes=votes)
    assert rep_cov["accepted"] is False
    assert any(r.startswith("coverage_drop_exceeded") for r in rep_cov["rejection_reasons"])

    # 4) Latency +25% & budget exceeded fail quality gate
    slow_expensive = [_make_output(c, latency_s=2.0, cost_usd=0.05) for c in cases]
    rep_ops = compare_coaching_runs(cases, base, slow_expensive, blind_votes=votes)
    assert any(r.startswith("p95_latency_exceeded") for r in rep_ops["rejection_reasons"])
    assert "budget_exceeded" in rep_ops["rejection_reasons"]

    # 5) Subgroup degradation (> 5 pp regression in support subgroup)
    bad_sub = list(cand)
    for i in range(6):
        bad_sub[i] = _make_output(
            cases[i],
            c8="failed" if cases[i].expected_decisions["C8_ownership"] == "passed" else "passed",
            c9="failed" if cases[i].expected_decisions["C9_closure"] == "passed" else "passed",
        )
    rep_sub = compare_coaching_runs(cases, base, bad_sub, blind_votes=votes)
    assert any(r.startswith("degraded_subgroups:") for r in rep_sub["rejection_reasons"])

    # 6) CLI invocation produces privacy-safe JSON
    cases_p = tmp_path / "cases.json"
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    votes_p = tmp_path / "votes.json"
    out_p = tmp_path / "report.json"
    cases_p.write_text(json.dumps([c.model_dump(mode="json") for c in cases]), encoding="utf-8")
    base_p.write_text(json.dumps([o.model_dump(mode="json") for o in base]), encoding="utf-8")
    cand_p.write_text(json.dumps([o.model_dump(mode="json") for o in cand]), encoding="utf-8")
    votes_p.write_text(json.dumps([v.model_dump(mode="json") for v in votes]), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_coaching_v2.py",
            "--cases",
            str(cases_p),
            "--baseline",
            str(base_p),
            "--candidate",
            str(cand_p),
            "--blind-votes",
            str(votes_p),
            "--output",
            str(out_p),
            "--require-locked-test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    saved_text = out_p.read_text(encoding="utf-8")
    saved = json.loads(saved_text)
    assert saved["accepted"] is True
    assert saved["frozen_transcript_candidate"]["verified_quote_rate"] == 1.0
    forbidden_keys = {
        "quote",
        "text",
        "transcript",
        "transcript_text",
        "segments",
        "evidence_spans",
    }

    def _collect_keys(obj: Any) -> set[str]:
        if isinstance(obj, dict):
            found = {str(k).lower() for k in obj}
            for val in obj.values():
                found |= _collect_keys(val)
            return found
        if isinstance(obj, list):
            found_list: set[str] = set()
            for item in obj:
                found_list |= _collect_keys(item)
            return found_list
        return set()

    assert not (_collect_keys(saved) & forbidden_keys)


def test_pr10_rollout_flags_shadow_mode_and_active_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uc = UserConfig()
    assert uc.coaching_v2.mode == "off"
    assert uc.diarization.mode == "off"
    ok, _ = check_coaching_v2_rollout_default()
    assert ok is True

    # Decoupled: activating diarization does NOT activate coaching_v2, and vice versa
    uc_cv2 = UserConfig(
        coaching_v2=CoachingV2RolloutConfig(
            mode="active",
            approved_profiles=["callcenter"],
            decision_record_ref="DEC-2026-10",
            store_dir=str(tmp_path / "cv2"),
        )
    )
    env = config_to_env(uc_cv2)
    assert env["SENTIMENT_COACHING_V2_MODE"] == "active"
    assert "SENTIMENT_DIARIZATION_MODE" not in env

    # Active mode fails closed without both approved profile & decision_record_ref
    dec_no_ref = resolve_coaching_v2_decision(
        CoachingV2RolloutConfig(
            mode="active", approved_profiles=["callcenter"], decision_record_ref=""
        ),
        profile="callcenter",
    )
    assert dec_no_ref.v2_active is False
    assert dec_no_ref.effective_profile == "callcenter"

    dec_approved = resolve_coaching_v2_decision(
        CoachingV2RolloutConfig(
            mode="active",
            approved_profiles=["callcenter"],
            decision_record_ref="DEC-2026-10",
        ),
        profile="callcenter",
    )
    assert dec_approved.v2_active is True
    assert dec_approved.effective_profile == "coaching_support_v2"
    assert dec_approved.effective_qa_scorecard == "coaching_support_v2"

    # Shadow mode: zero LLM calls, zero alerts triggered, primary CallStore untouched, no raw quotes written
    monkeypatch.setattr(
        "src.analysis.sentiment.SentimentPipeline.analyze",
        lambda self, texts, **_: [
            {"label": "neutral", "score": 0.8, "fallback": False} for _ in texts
        ],
    )

    def _fail_llm(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Shadow mode must never execute external LLM calls")

    monkeypatch.setattr(
        "src.llm.mistral_analyzer.ConversationMistralAnalyzer.analyze_full_conversation",
        _fail_llm,
    )

    alert_calls: list[Any] = []
    monkeypatch.setattr(
        "src.alerting.AlertEngine.check_from_aggregate", lambda *a, **kw: alert_calls.append(a)
    )

    shadow_dir = tmp_path / "cv2_shadow"
    pipe = CallAnalysisPipeline(
        profile="callcenter",
        use_mistral_llm=False,
        deep_analysis=False,
        coaching_v2_config=CoachingV2RolloutConfig(mode="shadow", store_dir=str(shadow_dir)),
        coaching_v2_store_dir=str(shadow_dir),
    )
    marker_text = "HEMLIG_SHADOW_CITAT_198001011234"
    segs = [
        {
            "speaker": "SPEAKER_00",
            "start": 0.0,
            "end": 2.0,
            "text": f"Hej! Jag hjälper dig. {marker_text}",
        },
        {
            "speaker": "SPEAKER_01",
            "start": 2.1,
            "end": 4.0,
            "text": "Tack, mitt ärende gäller faktura.",
        },
        {
            "speaker": "SPEAKER_00",
            "start": 4.1,
            "end": 6.5,
            "text": "Fakturagruppen ringer dig senast fredag.",
        },
    ]
    report = pipe.analyze_segments(segs)
    assert pipe.qa_scorecard == "standard_support_v1"
    assert report.results["qa"]["scorecard_name"] == "Standard_Support_QA_v1"
    assert alert_calls == []

    diffs = CoachingShadowDiffStore(store_dir=shadow_dir).list()
    assert len(diffs) == 1
    diff_json = json.dumps(diffs[0], ensure_ascii=False)
    assert marker_text not in diff_json
    assert diffs[0]["llm_calls"] == 0
    assert diffs[0]["alerts_emitted"] == 0
    assert diffs[0]["candidate_ok"] is True


def test_pr10_mid_job_disable_and_post_restart_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.delenv("SENTIMENT_COACHING_V2_KILL_SWITCH", raising=False)
    monkeypatch.setenv("SENTIMENT_COACHING_V2_MODE", "active")
    monkeypatch.setenv("SENTIMENT_COACHING_V2_APPROVED_PROFILES", "callcenter")
    monkeypatch.setenv("SENTIMENT_COACHING_V2_DECISION_REF", "DEC-2026-10")
    get_api_settings.cache_clear()

    started = threading.Event()
    release = threading.Event()

    def _paused_analyze(
        self: CallAnalysisPipeline, segments: list[dict[str, Any]], selected: Any = None
    ) -> Any:
        started.set()
        release.wait(timeout=5.0)
        return self._build_report(
            segments=[Segment.from_dict(s) for s in segments],
            results={
                "qa": {
                    "scorecard_name": "coaching_support_v2",
                    "scorecard_version": "2.0",
                    "assessment_method_version": "qa_coaching_support_v2",
                    "status": "passed",
                    "critical_status": "passed",
                    "coverage": 1.0,
                    "overall_qa_score": 92.0,
                    "criteria_results": [{"id": "C9_closure", "status": "passed"}],
                    "critical_obligations": [],
                }
            },
            llm_result={},
            proc_time=0.05,
            diarization=None,
        )

    monkeypatch.setattr(CallAnalysisPipeline, "analyze_segments", _paused_analyze)

    app = create_app()
    with TestClient(app) as client:
        sub = client.post(
            "/analysis/jobs",
            json={
                "profile": "callcenter",
                "use_mistral_llm": False,
                "deep_analysis": False,
                "call_id": "midjob_call_1",
                "segments": [
                    {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.5, "text": "Hej!"},
                    {"speaker": "SPEAKER_01", "start": 1.6, "end": 3.0, "text": "Tack!"},
                ],
            },
        )
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]
        assert started.wait(timeout=5.0)
        # Disable coaching_v2 mid-job before commit finishes
        monkeypatch.setenv("SENTIMENT_COACHING_V2_MODE", "off")
        release.set()

        for _ in range(50):
            st = client.get(f"/analysis/jobs/{job_id}").json()
            if st["status"] in {"completed", "completed_degraded", "failed"}:
                break
            time.sleep(0.05)

        asm_res = client.get("/calls/midjob_call_1/assessment")
        assert asm_res.status_code == 200
        asm_body = asm_res.json()
        assert asm_body["current_revision_invalidated"] is True
        assert asm_body["invalidations"][0]["reason"] == "coaching_v2_disabled_mid_job"

    # Post-restart rollback test: baseline v1 then v2 on call_restore_1 -> rollback -> restart app
    cstore = CallStore(tmp_path)
    cstore.save(
        "call_restore_1",
        {
            "status": "completed",
            "report": {
                "results": {
                    "qa": {
                        "scorecard_name": "standard_support_v1",
                        "scorecard_version": "1.0",
                        "assessment_method_version": "qa_closure_resolution_v2",
                        "status": "passed",
                        "critical_status": "not_applicable",
                        "coverage": 1.0,
                        "criteria_results": [{"id": "greeting", "status": "passed"}],
                    }
                }
            },
        },
        allow_verified_create=True,
    )
    cstore.save(
        "call_restore_1",
        {
            "status": "completed",
            "report": {
                "results": {
                    "qa": {
                        "scorecard_name": "coaching_support_v2",
                        "scorecard_version": "2.0",
                        "assessment_method_version": "qa_coaching_support_v2",
                        "status": "failed",
                        "critical_status": "failed",
                        "approval_blocked": True,
                        "approval_block_reasons": ["critical:id_verification"],
                        "coverage": 1.0,
                        "criteria_results": [{"id": "C8_ownership", "status": "failed"}],
                    }
                }
            },
        },
    )

    rb = execute_coaching_v2_rollback(
        cstore,
        state_dir=tmp_path,
        reason="emergency_rollback_test",
        invalidated_by="ops_lead",
        target_call_ids=["call_restore_1"],
    )
    assert rb["active"] is True
    assert "call_restore_1" in rb["affected_calls"]
    assert (tmp_path / "coaching_v2_rollback.json").is_file()

    # Recreate fresh app & store after restart with coaching_v2 off
    monkeypatch.setenv("SENTIMENT_COACHING_V2_MODE", "off")
    restarted_app = create_app()
    with TestClient(restarted_app) as restarted_client:
        restored_asm = restarted_client.get("/calls/call_restore_1/assessment")
        assert restored_asm.status_code == 200
        payload = restored_asm.json()
        assert payload["current_revision_invalidated"] is True
        assert payload["fallback_revision"]["scorecard_name"] == "standard_support_v1"
        assert payload["readable_revision"]["scorecard_name"] == "standard_support_v1"
        assert payload["source"]["scorecard_name"] == "standard_support_v1"

    # Verify foundational PR 01-06 guardrails stay intact after rollback:
    # 1) unknown speaker -> not_evaluable
    segs_unknown = [Segment(start=0.0, end=2.0, text="Hej och tack", speaker="UNKNOWN")]
    perf = compute_call_agent_performance(
        segs_unknown, role_map={}, sentiment_results=[], profile_name="callcenter"
    )
    assert perf.agent.status == "not_evaluable"
    # 2) QA with missing speech / zero evidence -> not_evaluable
    qa_safe = score_call_with_default_scorecard(
        segments=[],
        role_map={},
        local_signals={},
        profile_name="callcenter",
        use_llm=False,
    )
    assert qa_safe["status"] == "not_evaluable"
    # 3) Fabricated quote rejection still rejects ungrounded LLM advice
    accepted, rejections = validate_coaching_recommendations(
        [
            {
                "category": "avslut",
                "priority": "high",
                "observation": "Hittepå",
                "evidence_refs": [{"turn_id": "t99", "role": "agent", "quote": "Aldrig sagt"}],
                "alternative": "Bättre",
                "potential_impact": "Hög",
                "exercise": "Övning",
                "follow_up_metric": "avslut",
                "source": "llm",
            }
        ],
        segments=[{"speaker": "SPEAKER_00", "text": "Hej välkommen", "start": 0.0, "end": 1.0}],
        role_map={"SPEAKER_00": "agent"},
    )
    assert accepted == []
    assert len(rejections) == 1
    assert resolve_coaching_v2_config().mode == "off"
