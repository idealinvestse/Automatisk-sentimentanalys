"""Privacy-safe local baseline evaluator for docs/NEON_COACHING_CASES.json.

Runs offline without live LLM calls or audio and writes a local JSON baseline
report without raw transcript text, quotes, or PII.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_performance import (  # noqa: E402
    aggregate_agent_history,
    compute_call_agent_performance,
)
from src.analysis.active_listening import ActiveListeningBehaviorAnalyzer  # noqa: E402
from src.analysis.call_closure import CallClosureAnalyzer  # noqa: E402
from src.analysis.conversation_control import ConversationControlAnalyzer  # noqa: E402
from src.analysis.deep_path import unavailable_payload  # noqa: E402
from src.analysis.resolution_probability import ResolutionProbabilityPredictor  # noqa: E402
from src.api.call_store import CallStore  # noqa: E402
from src.api.schemas.models import build_analyzer_results  # noqa: E402
from src.caching import AggregateCache, precompute_agent_aggregates  # noqa: E402
from src.coaching_v2 import build_coaching_v2  # noqa: E402
from src.compliance_qa import QAScorer, score_call_with_default_scorecard  # noqa: E402
from src.core.models import AnalysisContext, Segment  # noqa: E402
from src.llm.response_validation import (  # noqa: E402
    validate_coaching_recommendations,
    validate_qa_llm_judgment,
)

DEFAULT_CASES_PATH = REPO_ROOT / "docs" / "NEON_COACHING_CASES.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "reports" / "neon_coaching_baseline_local.json"

_CODE_TO_SPEAKER = {
    "A": "agent",
    "K": "customer",
    "U": "UNKNOWN",
}
_LLM_STUB_IDS = frozenset({"K11", "K14", "K17"})


def _convert_turns(case_input: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    turns = list(case_input.get("turns") or [])
    raw_times = case_input.get("times")
    has_times = isinstance(raw_times, list) and len(raw_times) == len(turns)
    segments: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        code = str(turn)[0]
        speaker = _CODE_TO_SPEAKER.get(code, "UNKNOWN")
        seg: dict[str, Any] = {
            "speaker": speaker,
            "text": str(turn)[2:],
            "properties": {
                "turn_id": f"t{idx + 1}",
                "timing_known": has_times,
            },
        }
        if has_times and raw_times is not None:
            seg["start"] = float(raw_times[idx][0])
            seg["end"] = float(raw_times[idx][1])
        segments.append(seg)
    raw_words = case_input.get("words")
    if isinstance(raw_words, list) and segments:
        parsed_words = [
            {
                "word": str(word_entry[0]),
                "speaker": _CODE_TO_SPEAKER.get(str(word_entry[1]), "UNKNOWN"),
                "start": float(word_entry[2]),
                "end": float(word_entry[3]),
                "prob": 1.0,
            }
            for word_entry in raw_words
        ]
        if len(segments) == 1:
            segments[0]["words"] = parsed_words
        else:
            for pw in parsed_words:
                attached = False
                for seg in segments:
                    if (
                        "start" in seg
                        and "end" in seg
                        and seg["start"] <= pw["start"] <= seg["end"]
                    ):
                        seg.setdefault("words", []).append(pw)
                        attached = True
                        break
                if not attached:
                    segments[0].setdefault("words", []).append(pw)
    raw_ending = case_input.get("ending")
    if isinstance(raw_ending, str) and raw_ending.strip() and segments:
        segments[-1].setdefault("properties", {})["call_ending"] = raw_ending.strip()
    return segments, {"agent": "agent", "customer": "customer"}


def _stub_sentiment_for_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"label": "neutral", "score": 0.9} for _ in segments]


def _make_perf_report(empathy_score: float) -> dict[str, Any]:
    return {
        "agent_performance": {
            "agent": {
                "talk_ratio": 0.5,
                "talk_listen_ratio": 1.0,
                "question_density": 0.0,
                "lexical_formality": 0.5,
                "sentiment_variance": 0.0,
                "empathy_score": float(empathy_score),
                "de_escalation_effectiveness": 0.0,
                "intervention_count": 0,
                "compliance_flags": [],
                "num_agent_turns": 1,
                "num_customer_turns": 1,
                "total_talk_time_s": 2.0,
            },
            "customer": {
                "talk_ratio": 0.5,
                "sentiment_slope": 0.0,
                "sentiment_observations": 1,
                "frustration_peaks": 0,
                "question_count": 0,
                "resolution_indicators": 0.0,
            },
        }
    }


def _evaluate_cache_case(case: dict[str, Any]) -> dict[str, Any]:
    inp = case["input"]
    expect = case["expect"]
    agent_id = str(inp["agent_id"])
    window = str(inp.get("window", "7d"))
    empathies: list[float] = []
    cache_hits: list[bool] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = AggregateCache(cache_dir=tmpdir)
        for call_id, empathy in inp["requests"]:
            report = {"call_id": call_id, **_make_perf_report(float(empathy))}
            res = precompute_agent_aggregates(
                [report], cache=cache, agent_id=agent_id, window=window
            )
            empathies.append(float(res["averages"]["empathy_score"]))
            cache_hits.append(bool(res["cache_hit"]))
    passed = empathies == [float(v) for v in expect["empathy"]] and cache_hits == list(
        expect["cache_hit"]
    )
    return {
        "id": case["id"],
        "group": "cache",
        "audit": case.get("audit", []),
        "status": "pass" if passed else "gap_open",
        "gaps": [] if passed else ["cache_mismatch"],
        "observed": {
            "empathy": empathies,
            "cache_hit": cache_hits,
        },
    }


def _evaluate_timeseries_case(case: dict[str, Any]) -> dict[str, Any]:
    inp = case["input"]
    expect = case["expect"]
    calls = inp["calls"]
    orders = inp["orders"]
    agent_id = str(inp["agent_id"])
    trends: list[str] = []
    filtered_ids: list[str] = []

    for order_idx, order in enumerate(orders):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = CallStore(Path(tmpdir))
            for idx in order:
                cid, occ_at, emp = calls[idx]
                store.save(
                    str(cid),
                    {
                        "status": "completed",
                        "agent_id": agent_id,
                        "assignment_status": "verified",
                        "assignment_source": "operator_manual",
                        "occurred_at": str(occ_at),
                        "report": _make_perf_report(float(emp)),
                    },
                    allow_verified_create=True,
                )
            records = store.iter_all()
            full_hist = aggregate_agent_history(records, agent_id=agent_id)
            trends.append(str(full_hist["trend_empathy"]))
            if order_idx == 0:
                filtered_hist = aggregate_agent_history(
                    records,
                    agent_id=agent_id,
                    from_ts=inp["from"],
                    to_ts=inp["to"],
                )
                filtered_ids = list(filtered_hist["included_call_ids"])

    same_trend = len(set(trends)) == 1 and trends[0] == "improving"
    gaps: list[str] = []
    if not same_trend:
        gaps.append("trend_depends_on_input_order")
    if filtered_ids != list(expect["filtered_ids"]):
        gaps.append("utc_half_open_range_mismatch")
    return {
        "id": case["id"],
        "group": "timeseries",
        "audit": case.get("audit", []),
        "status": "pass" if not gaps else "gap_open",
        "gaps": gaps,
        "observed": {
            "trends_by_order": trends,
            "same_full_period_trend": same_trend,
            "filtered_ids": filtered_ids,
        },
    }


def _evaluate_assignment_case(case: dict[str, Any]) -> dict[str, Any]:
    inp = case["input"]
    expect = case["expect"]
    agent_id = str(inp["agent_id"])
    with tempfile.TemporaryDirectory() as tmpdir:
        store = CallStore(Path(tmpdir))
        for cid, assigned_agent, status in inp.get("assignments", []):
            source = (
                "operator_manual"
                if status == "verified"
                else ("unverified_hint" if status == "unverified" else "none")
            )
            store.save(
                str(cid),
                {
                    "status": "completed",
                    "agent_id": assigned_agent,
                    "assignment_status": status,
                    "assignment_source": source,
                    "occurred_at": "2026-03-01T10:00:00Z",
                    "report": _make_perf_report(0.8),
                },
                allow_verified_create=True,
            )
        hist = aggregate_agent_history(store.iter_all(), agent_id=agent_id)

    included = list(hist["included_call_ids"])
    individual_excluded = list(hist["excluded_individual_call_ids"])
    gaps: list[str] = []
    if included != list(expect["included"]):
        gaps.append("server_attribution_included_mismatch")
    if individual_excluded != list(expect["individual_excluded"]):
        gaps.append("server_attribution_excluded_mismatch")
    return {
        "id": case["id"],
        "group": "assignments",
        "audit": case.get("audit", []),
        "status": "pass" if not gaps else "gap_open",
        "gaps": gaps,
        "observed": {
            "assignment_count": len(inp.get("assignments", [])),
            "included": included,
            "individual_excluded": individual_excluded,
        },
    }


def _evaluate_dialogue_or_llm_case(case: dict[str, Any], *, group: str) -> dict[str, Any]:
    segments, role_map = _convert_turns(case["input"])
    sentiments = _stub_sentiment_for_segments(segments)
    perf = compute_call_agent_performance(segments, role_map=role_map, sentiment_results=sentiments)
    qa = score_call_with_default_scorecard(
        segments,
        role_map=role_map,
        local_signals={"agent_performance": perf.model_dump(), "sentiment": sentiments},
        use_llm=False,
    )

    seg_objs = [Segment.from_dict(s) for s in segments]
    listening = ActiveListeningBehaviorAnalyzer().analyze(
        AnalysisContext(segments=seg_objs, results={"role": {"roles": role_map}})
    )
    resolution_pred = ResolutionProbabilityPredictor().analyze(
        AnalysisContext(
            segments=seg_objs,
            results={"role": {"roles": role_map}, "sentiment": sentiments},
        )
    )

    criteria_map = {
        cr["id"]: cr
        for cr in (qa.get("criteria_results") or [])
        if isinstance(cr, dict) and cr.get("id")
    }
    criteria_status = {cid: cr.get("status") for cid, cr in criteria_map.items()}

    expect = case["expect"]
    gaps: list[str] = []
    case_id = str(case["id"])
    agent_questions = perf.agent.question_count
    emp_metric = perf.agent.metrics_v2.get("empathy")

    if case_id == "K01":
        if criteria_status.get("closing") != "failed":
            gaps.append("closing_passed_despite_unresolved")
        if criteria_status.get("documentation") != "failed":
            gaps.append("negated_documentation_counted_as_passed")
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("resolution_status_mismatch")
    elif case_id == "K02":
        if criteria_status.get("closing") != "passed":
            gaps.append("closing_false_negative")
        if emp_metric is None or emp_metric.status != expect["empathy"]:
            gaps.append("empathy_applicability_not_distinguished")
        if criteria_status.get("empathy") != expect["empathy"]:
            gaps.append("qa_empathy_applicability_mismatch")
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("structured_resolution_status_mismatch")
    elif case_id == "K03":
        if criteria_status.get("closing") != "passed":
            gaps.append("closing_false_negative")
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("pending_resolution_status_mismatch")
        if qa.get("resolution_owner") is not expect["owner"]:
            gaps.append("pending_owner_mismatch")
        if qa.get("resolution_timeframe") is not expect["timeframe"]:
            gaps.append("pending_timeframe_mismatch")
    elif case_id == "K04":
        if listening.get("backchannel_count", 0) != expect["agent_backchannels"]:
            gaps.append("customer_word_substring_counted_as_agent_backchannel")
        if listening.get("listening_score") is not None:
            gaps.append("listening_score_not_null_when_no_agent_turns")
        if listening.get("tips"):
            gaps.append("agent_tips_emitted_when_no_agent_turns")
    elif case_id == "K05":
        if perf.agent.overlap_seconds != float(expect["overlap_s"]):
            gaps.append("unexpected_overlap_seconds")
        if perf.agent.intervention_count != expect["interventions"]:
            gaps.append("normal_pause_counted_as_intervention")
    elif case_id == "K06":
        if perf.agent.overlap_seconds != float(expect["overlap_s"]):
            gaps.append("overlap_seconds_mismatch")
        if perf.agent.overlap_review_needed is not expect["review_overlap"]:
            gaps.append("overlap_review_not_flagged")
        overlap_penalty_flags = [
            f for f in perf.agent.compliance_flags if "overlap" in f or "interrupt" in f
        ]
        if overlap_penalty_flags or listening.get("automatic_penalty"):
            gaps.append("automatic_penalty_emitted_for_overlap")
    elif case_id == "K07":
        if agent_questions != expect["agent_questions"]:
            gaps.append(
                f"question_overcount_expected_{expect['agent_questions']}_got_{agent_questions}"
            )
    elif case_id == "K08":
        if (
            perf.agent.talk_ratio is not None
            or perf.agent.empathy_score is not None
            or perf.agent.de_escalation_effectiveness is not None
            or perf.agent.status != expect["agent_status"]
            or perf.agent.compliance_flags
        ):
            gaps.append("fabricated_fallback_scores_for_unknown_agent")
    elif case_id == "K11":
        raw_ev_refs = [
            {"turn_id": item[0], "role": item[1], "quote": item[2]}
            for item in (case["input"].get("invalid_evidence") or [])
        ]
        raw_recs = [
            case["input"].get("invalid_recommendation"),
            {
                "category": "ownership",
                "priority": "medium",
                "observation": "Test",
                "evidence_refs": raw_ev_refs,
                "exercise": "Övning",
                "follow_up_metric": "metric",
            },
        ]
        acc_recs, _ = validate_coaching_recommendations(
            raw_recs, segments=segments, role_map=role_map
        )
        ok_ev, _, _, _ = validate_qa_llm_judgment(
            {
                "score": 0.9,
                "passed": True,
                "evidence_refs": raw_ev_refs,
                "reason": "stub",
            },
            segments=segments,
            role_map=role_map,
            target_role="agent",
        )
        no_llm_crit = {
            "id": "tone_professional",
            "description": "Test",
            "weight": 10,
            "detection_method": "llm",
        }

        class _InvalidJudgeClient:
            def structured_chat(self, **_kwargs):
                return {
                    "score": 0.9,
                    "passed": True,
                    "evidence_refs": raw_ev_refs,
                    "reason": "stub",
                }, {"cost_usd": 0.0}

        class _StubAnalyzer:
            client = _InvalidJudgeClient()

        qa_invalid = QAScorer(
            scorecard={
                "name": "k11",
                "version": "1",
                "overall_pass_threshold": 75,
                "criteria": [no_llm_crit],
            },
            analyzer=_StubAnalyzer(),
        ).score_conversation(segments, role_map=role_map)
        acc_k11, rej_k11 = validate_coaching_recommendations(
            raw_recs, segments=segments, role_map=role_map
        )
        raw_results_k11 = {
            "qa": qa,
            "agent_performance": perf.model_dump(),
            "actionable_coaching": unavailable_payload("actionable_coaching"),
            "agent_assessment": {
                "specific_coaching_recommendations": acc_k11,
                "rejected_recommendations": rej_k11,
                "source": "llm",
            },
            "llm": {"llm_used": True, "meta": {"llm_used": True}},
            "llm_telemetry": {
                "llm_calls": 1,
                "rejected_recommendations_count": len(rej_k11),
                "rejection_reasons": [str(r.get("reason") or "") for r in rej_k11],
            },
        }
        raw_results_k11["coaching_v2"] = build_coaching_v2(raw_results_k11, segments=segments)
        typed_k11 = build_analyzer_results(raw_results_k11).coaching_v2
        lim_codes_11 = {lim.code for lim in typed_k11.limitations} if typed_k11 else set()
        if (
            ok_ev
            or acc_recs
            or qa_invalid.passed is True
            or typed_k11 is None
            or len(typed_k11.verified_llm_recommendations) != expect["accepted_recommendations"]
            or typed_k11.rejected_llm_count != len(raw_recs)
            or "rejected_llm_recommendations" not in lim_codes_11
        ):
            gaps.append("invalid_llm_evidence_accepted")
    elif case_id == "K14":
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("pending_resolution_status_mismatch")
        if qa.get("resolution_owner") is not expect["owner"]:
            gaps.append("pending_owner_mismatch")
        if qa.get("resolution_timeframe") is not expect["timeframe"]:
            gaps.append("pending_timeframe_mismatch")
        if (criteria_status.get("closing") == "passed") is not expect["closing_passed"]:
            gaps.append("closing_passed_mismatch")
        acc14, rej14 = validate_coaching_recommendations(
            [
                {
                    "category": "ownership",
                    "priority": "medium",
                    "observation": "Telefonisten tar ansvar utan konkret tidsram.",
                    "evidence_refs": [
                        {"turn_id": "t2", "role": "agent", "quote": "Jag återkommer."}
                    ],
                    "reviewed_range": ["t1", "t3"],
                    "alternative": "Jag återkommer senast kl 15 i morgon.",
                    "potential_impact": "Tydligare förväntan minskar återanrop.",
                    "exercise": "Avsluta öppna ärenden med ansvarig, kontaktväg och verifierad tidsram.",
                    "follow_up_metric": "pending_with_verified_timeframe",
                }
            ],
            segments=segments,
            role_map=role_map,
        )
        raw_results_k14 = {
            "qa": qa,
            "agent_performance": perf.model_dump(),
            "actionable_coaching": unavailable_payload("actionable_coaching"),
            "agent_assessment": {
                "specific_coaching_recommendations": acc14,
                "rejected_recommendations": rej14,
                "source": "llm",
            },
            "llm": {"llm_used": True, "meta": {"llm_used": True}},
            "llm_telemetry": {
                "llm_calls": 1,
                "rejected_recommendations_count": len(rej14),
            },
        }
        raw_results_k14["coaching_v2"] = build_coaching_v2(raw_results_k14, segments=segments)
        typed_k14 = build_analyzer_results(raw_results_k14).coaching_v2
        rule_ids_14 = {obs.rule_id for obs in typed_k14.local_observations} if typed_k14 else set()
        if (
            typed_k14 is None
            or len(typed_k14.verified_llm_recommendations) != 1
            or typed_k14.verified_llm_recommendations[0].category != expect["coaching_category"]
            or typed_k14.verified_llm_recommendations[0].evidence_refs[0].turn_id
            != expect["evidence_turn"]
            or typed_k14.verified_llm_recommendations[0].review_status != "pending"
            or typed_k14.verified_llm_recommendations[0].source != "llm"
            or "pending_missing_timeframe" not in rule_ids_14
        ):
            gaps.append("k14_verified_coaching_v2_failed")
    elif case_id == "K17":
        val_ev = case["input"].get("valid_evidence") or []
        inval_ev = case["input"].get("invalid_evidence") or []
        acc17, rej17 = validate_coaching_recommendations(
            [
                {
                    "category": "followup",
                    "priority": "medium",
                    "observation": "Tidsram saknar klockslag.",
                    "evidence_refs": [
                        {"turn_id": val_ev[0], "role": val_ev[1], "quote": val_ev[2]}
                    ],
                    "exercise": "Lägg till klockslag.",
                    "follow_up_metric": "pending_with_verified_timeframe",
                },
                {
                    "category": "followup",
                    "priority": "low",
                    "observation": "Fel tur.",
                    "evidence_refs": [
                        {"turn_id": item[0], "role": item[1], "quote": item[2]} for item in inval_ev
                    ],
                    "exercise": "Test",
                    "follow_up_metric": "metric",
                },
            ],
            segments=segments,
            role_map=role_map,
        )
        raw_results_k17 = {
            "qa": qa,
            "agent_performance": perf.model_dump(),
            "actionable_coaching": unavailable_payload("actionable_coaching"),
            "agent_assessment": {
                "specific_coaching_recommendations": acc17,
                "rejected_recommendations": rej17,
                "source": "llm",
            },
            "llm": {"llm_used": True, "meta": {"llm_used": True}},
            "llm_telemetry": {
                "llm_calls": 1,
                "rejected_recommendations_count": len(rej17),
                "rejection_reasons": [str(r.get("reason") or "") for r in rej17],
            },
        }
        raw_results_k17["coaching_v2"] = build_coaching_v2(raw_results_k17, segments=segments)
        typed_k17 = build_analyzer_results(raw_results_k17).coaching_v2
        lim_codes_17 = {lim.code for lim in typed_k17.limitations} if typed_k17 else set()
        if (
            typed_k17 is None
            or typed_k17.local_coaching_status != "unavailable"
            or len(typed_k17.verified_llm_recommendations)
            != expect["visible_verified_recommendations"]
            or typed_k17.verified_llm_recommendations[0].evidence_refs[0].turn_id
            != expect["anchor"]
            or typed_k17.rejected_llm_count != len(rej17)
            or "local_coaching_unavailable" not in lim_codes_17
            or "rejected_llm_recommendations" not in lim_codes_17
        ):
            gaps.append("k17_partial_validation_failed")
    elif case_id == "K12":
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("resolution_status_mismatch")
        if qa.get("resolution_confirmed") is not expect["confirmed"]:
            gaps.append("resolution_confirmed_despite_objection")
    elif case_id == "K13":
        if qa.get("resolution_status") != expect["resolution"]:
            gaps.append("resolution_status_mismatch")
        if (
            perf.customer.customer_recovery is not expect["customer_recovery"]
            or resolution_pred.get("customer_recovery") is not expect["customer_recovery"]
            or resolution_pred.get("resolution_probability") is not None
            or resolution_pred.get("is_verified_fcr") is not False
        ):
            gaps.append("agent_politeness_misattributed_as_customer_recovery")
    elif case_id == "K16":
        if qa.get("closure_status") != expect["closing"]:
            gaps.append("abrupt_ending_closure_status_mismatch")
        if qa.get("closing_penalty") is not expect["closing_penalty"]:
            gaps.append("abrupt_ending_penalized_closing")
        if "closing" in (qa.get("failed_criteria") or []):
            gaps.append("abrupt_ending_closing_in_failed_criteria")
    elif case_id == "K15":
        qa_emp = criteria_map.get("empathy") or {}
        qa_spans = qa_emp.get("evidence_spans") or []
        excluded = str(expect["agent_quote_excludes"]).lower()
        leaked_span = any(
            isinstance(sp, dict)
            and sp.get("speaker_role") == "agent"
            and excluded in str(sp.get("text") or "").lower()
            for sp in qa_spans
        )
        if perf.agent.empathy_score is not None or qa_emp.get("passed") is True or leaked_span:
            gaps.append("word_level_agent_evidence_filter_failed")
    elif case_id in {"K19", "K20", "K21", "K22"}:
        ctrl = ConversationControlAnalyzer().analyze(
            AnalysisContext(
                segments=seg_objs,
                results={
                    "role": {"roles": role_map},
                    "sentiment": sentiments,
                    "active_listening": listening,
                },
            )
        )
        clos = CallClosureAnalyzer().analyze(
            AnalysisContext(
                segments=seg_objs,
                results={
                    "role": {"roles": role_map},
                    "sentiment": sentiments,
                    "conversation_control": ctrl,
                },
            )
        )
        if case_id == "K19":
            if (
                ctrl.get("needs_count") != expect["needs"]
                or clos.get("resolution_status") != expect["resolution"]
                or clos.get("open_needs_count") != expect["open_needs"]
                or ctrl.get("open_needs_count") != expect["open_needs"]
            ):
                gaps.append("k19_multi_need_closure_mismatch")
        elif case_id == "K20":
            handover_status = (clos.get("handover_assessment") or {}).get("status")
            if (
                clos.get("ending_type") != expect["ending"]
                or clos.get("normal_closing_status") != expect["normal_closing"]
                or clos.get("confirmed_resolved") is not expect["confirmed_resolved"]
                or handover_status != "passed"
            ):
                gaps.append("k20_handover_closure_mismatch")
        elif case_id == "K21":
            if (
                clos.get("resolution_status") != expect["resolution"]
                or clos.get("normal_closing_status") != expect["closing"]
                or clos.get("confirmed_resolved") is not True
            ):
                gaps.append("k21_confirmed_closure_mismatch")
        elif case_id == "K22" and (
            ctrl.get("repeated_question_review") is not expect["repeated_question_review"]
            or ctrl.get("progression_evidence") != expect["progression_evidence"]
        ):
            gaps.append("k22_repeated_question_loop_mismatch")

        observed_ctrl_clos = {
            "control_needs_count": ctrl.get("needs_count"),
            "control_open_needs_count": ctrl.get("open_needs_count"),
            "control_repeated_question_review": ctrl.get("repeated_question_review"),
            "control_progression_evidence": list(ctrl.get("progression_evidence") or []),
            "closure_resolution_status": clos.get("resolution_status"),
            "closure_normal_closing_status": clos.get("normal_closing_status"),
            "closure_confirmed_resolved": clos.get("confirmed_resolved"),
            "closure_handover_status": (clos.get("handover_assessment") or {}).get("status"),
        }
    else:
        observed_ctrl_clos = {}

    if case_id not in {"K19", "K20", "K21", "K22"}:
        observed_ctrl_clos = {}

    status = "pass" if not gaps else "gap_open"

    return {
        "id": case_id,
        "group": group,
        "audit": case.get("audit", []),
        "status": status,
        "gaps": gaps,
        "observed": {
            "qa_status": qa.get("status"),
            "qa_score": qa.get("overall_qa_score"),
            "closing_status": criteria_status.get("closing"),
            "closure_status": qa.get("closure_status"),
            "closing_penalty": qa.get("closing_penalty"),
            "resolution_status": qa.get("resolution_status"),
            "resolution_confirmed": qa.get("resolution_confirmed"),
            "resolution_owner": qa.get("resolution_owner"),
            "resolution_timeframe": qa.get("resolution_timeframe"),
            "ending_type": qa.get("ending_type"),
            "documentation_claim_type": qa.get("documentation_claim_type"),
            "documentation_crm_verified": qa.get("documentation_crm_verified"),
            "empathy_status": criteria_status.get("empathy"),
            "documentation_status": criteria_status.get("documentation"),
            "agent_talk_ratio": perf.agent.talk_ratio,
            "agent_empathy": perf.agent.empathy_score,
            "agent_questions": agent_questions,
            "customer_recovery": perf.customer.customer_recovery,
            "customer_resolution_indicators": perf.customer.resolution_indicators,
            "resolution_probability_coach": resolution_pred.get("resolution_probability"),
            "active_listening_backchannels": listening.get("backchannel_count"),
            "active_listening_score": listening.get("listening_score"),
            "active_listening_tips_count": len(listening.get("tips") or []),
            "compliance_flag_count": len(perf.agent.compliance_flags),
            **observed_ctrl_clos,
        },
    }


def build_baseline_report(cases_path: Path | None = None) -> dict[str, Any]:
    """Evaluate all coaching specification cases without storing any raw text."""
    path = cases_path or DEFAULT_CASES_PATH
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)

    results: list[dict[str, Any]] = []
    for case in raw.get("cases", []):
        cid = str(case["id"])
        if cid == "K09":
            results.append(_evaluate_cache_case(case))
        elif cid == "K10":
            results.append(_evaluate_timeseries_case(case))
        elif cid == "K18":
            results.append(_evaluate_assignment_case(case))
        elif cid in _LLM_STUB_IDS:
            results.append(_evaluate_dialogue_or_llm_case(case, group="llm_stub"))
        else:
            results.append(_evaluate_dialogue_or_llm_case(case, group="dialogue"))

    counts = {
        "total": len(results),
        "pass": sum(1 for r in results if r["status"] == "pass"),
        "gap_open": sum(1 for r in results if r["status"] == "gap_open"),
        "not_implemented_yet": sum(1 for r in results if r["status"] == "not_implemented_yet"),
    }
    return {
        "schema_version": 1,
        "spec_version": raw.get("version"),
        "privacy": "no_raw_transcript_text",
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": counts,
        "cases": results,
    }


def write_baseline_report(
    output_path: Path | None = None,
    cases_path: Path | None = None,
) -> Path:
    target = output_path or DEFAULT_OUTPUT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    report = build_baseline_report(cases_path)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def main() -> int:
    out = write_baseline_report()
    data = json.loads(out.read_text(encoding="utf-8"))
    counts = data["counts"]
    print(
        f"Neon coaching baseline saved -> {out} "
        f"(total={counts['total']}, pass={counts['pass']}, "
        f"gap_open={counts['gap_open']}, not_implemented_yet={counts['not_implemented_yet']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
