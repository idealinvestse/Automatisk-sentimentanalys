"""Tests for PR 07: conversation_control & call_closure analyzers, opt-in profile, LLM guardrails, and API contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.analysis.call_closure import CallClosureAnalyzer
from src.analysis.ccp import select_analyzers_runtime
from src.analysis.conversation_control import ConversationControlAnalyzer
from src.analysis.registry import get_registered_analyzers, resolve_analyzers_for_profile
from src.analysis.schemas import validate_analyzer_result
from src.api.app import create_app
from src.api.schemas import CallClosureResult, ConversationControlResult, build_analyzer_results
from src.core.conversation_control import (
    analyze_call_closure,
    analyze_conversation_control,
    reconcile_control_and_closure_with_llm,
)
from src.core.models import AnalysisContext, Segment
from src.llm.client_factory import ResolvedLLMClient
from src.llm.groq_analyzer import GroqAnalyzer
from src.llm.mistral_analyzer import ConversationMistralAnalyzer
from src.llm.prompts import build_holistic_control_context
from src.profiles import PROFILE_SPECS

_CASES_PATH = Path(__file__).resolve().parents[1] / "docs" / "NEON_COACHING_CASES.json"


def _load_cases() -> dict[str, dict[str, Any]]:
    raw = json.loads(_CASES_PATH.read_text(encoding="utf-8"))
    return {c["id"]: c for c in raw["cases"]}


def _segments_and_roles_for_case(
    case: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    segs: list[dict[str, Any]] = []
    for idx, line in enumerate(case["input"]["turns"]):
        code = str(line)[0]
        if code == "A":
            speaker = "SPEAKER_00"
        elif code == "K":
            speaker = "SPEAKER_01"
        else:
            speaker = "UNKNOWN"
        segs.append(
            {
                "speaker": speaker,
                "text": str(line)[2:],
                "start": float(idx * 4),
                "end": float(idx * 4 + 3),
                "properties": {"turn_id": f"t{idx + 1}", "timing_known": True},
            }
        )
    return segs, role_map


def test_opt_in_gating_and_profile_policy() -> None:
    reg = get_registered_analyzers()
    assert "conversation_control" in reg
    assert "call_closure" in reg

    for default_profile in ("callcenter", "support"):
        selected = resolve_analyzers_for_profile(default_profile)
        assert "conversation_control" not in selected
        assert "call_closure" not in selected

    v2_selected = resolve_analyzers_for_profile("coaching_support_v2")
    assert "conversation_control" in v2_selected
    assert "call_closure" in v2_selected

    # Short 3-turn calls (K19, K20) must retain opt-in control/closure analyzers.
    short_kept = select_analyzers_runtime(v2_selected, segment_count=3)
    assert "conversation_control" in short_kept
    assert "call_closure" in short_kept

    assert PROFILE_SPECS["coaching_support_v2"]["llm"]["anonymize_before_llm"] is True


def test_k19_to_k22_needs_evidence_and_strict_schema() -> None:
    cases = _load_cases()

    # K19: multi-need ("adress" resolved + "faktura" open) -> partially_resolved, open_needs=1
    segs19, rmap19 = _segments_and_roles_for_case(cases["K19"])
    ctrl19 = ConversationControlAnalyzer().analyze(
        AnalysisContext(
            segments=[Segment.from_dict(s) for s in segs19],
            results={"role": {"roles": rmap19}},
        )
    )
    clos19 = CallClosureAnalyzer().analyze(
        AnalysisContext(
            segments=[Segment.from_dict(s) for s in segs19],
            results={"role": {"roles": rmap19}, "conversation_control": ctrl19},
        )
    )
    validate_analyzer_result("conversation_control", ctrl19)
    validate_analyzer_result("call_closure", clos19)
    assert ctrl19["needs_count"] == 2
    assert ctrl19["open_needs_count"] == 1
    assert clos19["open_needs_count"] == 1
    assert clos19["resolution_status"] == "partially_resolved"
    assert clos19["confirmed_resolved"] is False
    assert clos19["open_need_ids"] == ["need_2"]
    for need in ctrl19["needs"]:
        assert set(
            (
                "need_id",
                "opening_turn",
                "affected_turns",
                "status",
                "action_taken",
                "remaining_obstacle",
                "evidence_refs",
            )
        ) <= set(need.keys())
    assert ctrl19["needs"][0]["status"] == "confirmed_resolved"
    assert ctrl19["needs"][1]["status"] == "unresolved"
    assert ctrl19["needs"][1]["remaining_obstacle"]

    # K20: handover -> normal_closing not_applicable, handover assessed separately
    segs20, rmap20 = _segments_and_roles_for_case(cases["K20"])
    ctrl20 = analyze_conversation_control(segs20, role_map=rmap20)
    clos20 = analyze_call_closure(segs20, role_map=rmap20, control_result=ctrl20)
    assert clos20["ending_type"] == "handover"
    assert clos20["normal_closing_status"] == "not_applicable"
    assert clos20["confirmed_resolved"] is False
    assert clos20["handover_assessment"]["applicable"] is True
    assert clos20["handover_assessment"]["status"] == "passed"
    assert ctrl20["dimensions"]["closing"]["status"] == "not_applicable"

    # K21: confirmed resolution + normal closing passed
    segs21, rmap21 = _segments_and_roles_for_case(cases["K21"])
    ctrl21 = analyze_conversation_control(segs21, role_map=rmap21)
    clos21 = analyze_call_closure(segs21, role_map=rmap21, control_result=ctrl21)
    assert clos21["resolution_status"] == "confirmed_resolved"
    assert clos21["normal_closing_status"] == "passed"
    assert clos21["confirmed_resolved"] is True
    assert ctrl21["dimensions"]["closing"]["status"] == "passed"

    # K22: repeated question loop on single-token verb ("startat")
    segs22, rmap22 = _segments_and_roles_for_case(cases["K22"])
    ctrl22 = analyze_conversation_control(segs22, role_map=rmap22)
    assert ctrl22["repeated_question_review"] is True
    assert ctrl22["progression_evidence"] == ["t2", "t3", "t4"]
    assert ctrl22["dimensions"]["needs_discovery"]["status"] == "failed"
    assert ctrl22["dimensions"]["progression"]["status"] == "failed"
    assert ctrl22["dimensions"]["listening"]["status"] == "failed"


def test_counterchecks_and_phase_backtracking() -> None:
    # 1. ID verification question + long talk time + confirming overlap + direct fix ownership
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    segs = [
        {"speaker": "SPEAKER_01", "text": "Jag vill ändra min adress.", "start": 0.0, "end": 4.0},
        {
            "speaker": "SPEAKER_00",
            "text": "Självklart, kan du uppge ditt personnummer så jag kan verifiera din identitet?",
            "start": 4.5,
            "end": 18.0,
        },
        {"speaker": "SPEAKER_01", "text": "19850101-1234.", "start": 18.5, "end": 21.0},
        {
            "speaker": "SPEAKER_00",
            "text": "Tack, kan du upprepa ditt personnummer för en extra säkerhetskontroll?",
            "start": 21.5,
            "end": 27.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Jag har uppdaterat din adress nu.",
            "start": 27.5,
            "end": 35.0,
        },
        {"speaker": "SPEAKER_01", "text": "Nu fungerar det, tack!", "start": 35.5, "end": 38.0},
        {
            "speaker": "SPEAKER_00",
            "text": "Vad bra. Finns det något mer?",
            "start": 38.5,
            "end": 41.0,
        },
        {"speaker": "SPEAKER_01", "text": "Nej tack.", "start": 41.5, "end": 43.0},
    ]
    ctrl = analyze_conversation_control(
        segs,
        role_map=role_map,
        active_listening={"positive_pause_count": 2, "automatic_penalty": False},
    )
    assert ctrl["repeated_question_review"] is False
    assert (
        ctrl["dimensions"]["structure"]["countercheck_applied"]
        == "simple_single_need_no_agenda_required"
    )
    assert ctrl["dimensions"]["needs_discovery"]["countercheck_applied"] == "id_verification_exempt"
    assert (
        ctrl["dimensions"]["progression"]["countercheck_applied"] == "talk_time_alone_not_penalized"
    )
    assert (
        ctrl["dimensions"]["listening"]["countercheck_applied"]
        == "confirming_overlap_not_penalized"
    )
    assert (
        ctrl["dimensions"]["ownership"]["countercheck_applied"] == "no_unsupported_promise_required"
    )
    assert ctrl["dimensions"]["ownership"]["status"] == "not_applicable"

    # 2. Controlled backtracking in phase_timeline when resolved call re-opens objection
    backtrack_segs = [
        {"speaker": "SPEAKER_01", "text": "Jag kan inte logga in.", "start": 0.0, "end": 3.0},
        {"speaker": "SPEAKER_00", "text": "Prova att logga in nu.", "start": 3.5, "end": 6.0},
        {
            "speaker": "SPEAKER_01",
            "text": "Nu fungerar det, jag är inne.",
            "start": 6.5,
            "end": 9.0,
        },
        {
            "speaker": "SPEAKER_01",
            "text": "Nej vänta, problemet kvarstår med fakturan.",
            "start": 9.5,
            "end": 12.0,
        },
        {"speaker": "SPEAKER_00", "text": "Jag kopplar dig vidare.", "start": 12.5, "end": 15.0},
    ]
    bt_ctrl = analyze_conversation_control(backtrack_segs, role_map=role_map)
    assert bt_ctrl["returned_to_earlier_phase"] is True
    assert any(step["returned_to_earlier_phase"] for step in bt_ctrl["phase_timeline"])


def test_completeness_and_unknown_speaker_safeguards() -> None:
    role_map = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    tail_segs = [
        {
            "speaker": "SPEAKER_01",
            "text": "Nu fungerar det, tack!",
            "start": 0.0,
            "end": 3.0,
            "properties": {"missing_opening": True},
        },
        {"speaker": "SPEAKER_00", "text": "Bra, finns det något mer?", "start": 3.5, "end": 6.0},
    ]
    c_mo = analyze_conversation_control(tail_segs, role_map=role_map)
    assert c_mo["status"] == "partial"
    assert c_mo["transcript_completeness"] == "missing_opening"
    assert "samtalets inledning saknas" in c_mo["what_is_missing"]
    assert c_mo["dimensions"]["structure"]["status"] == "not_evaluable"
    assert c_mo["dimensions"]["needs_discovery"]["status"] == "not_evaluable"
    assert c_mo["dimensions"]["progression"]["status"] == "not_evaluable"

    c_ph = analyze_conversation_control(
        tail_segs, role_map=role_map, partial_meta={"incremental": True, "reconciled": False}
    )
    cl_ph = analyze_call_closure(
        tail_segs,
        role_map=role_map,
        control_result=c_ph,
        partial_meta={"incremental": True, "reconciled": False},
    )
    assert c_ph["status"] == "partial"
    assert cl_ph["confirmed_resolved"] is False
    assert cl_ph["normal_closing_status"] == "not_evaluable"

    cut_segs = [
        {
            "speaker": "SPEAKER_01",
            "text": "Jag vill avsluta mitt abonnemang.",
            "start": 0.0,
            "end": 3.0,
            "properties": {"call_ending": "recording_cut"},
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Jag tittar på det direkt.",
            "start": 3.5,
            "end": 6.0,
            "properties": {"call_ending": "recording_cut"},
        },
    ]
    cl_cut = analyze_call_closure(cut_segs, role_map=role_map)
    assert cl_cut["ending_type"] == "recording_cut"
    assert cl_cut["normal_closing_status"] == "not_evaluable"
    assert cl_cut["confirmed_resolved"] is False

    unk_segs = [{"speaker": "UNKNOWN", "text": "Jag behöver hjälp.", "start": 0.0, "end": 3.0}]
    c_unk = analyze_conversation_control(unk_segs, role_map={})
    cl_unk = analyze_call_closure(unk_segs, role_map={}, control_result=c_unk)
    assert c_unk["status"] == "not_evaluable"
    assert "verifierad talarroll (telefonist)" in c_unk["what_is_missing"]
    assert cl_unk["status"] == "not_evaluable"
    assert cl_unk["confirmed_resolved"] is False


def test_holistic_llm_enrichment_quote_free_and_guardrails() -> None:
    segs = [
        {
            "speaker": "SPEAKER_01",
            "text": "Jag vill ändra min adress och ring 070-1234567.",
            "start": 0.0,
            "end": 4.0,
        },
        {
            "speaker": "SPEAKER_00",
            "text": "Har du startat om? Har du startat om?",
            "start": 4.5,
            "end": 8.0,
        },
    ]
    rmap = {"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
    ctrl = analyze_conversation_control(
        [
            {
                "speaker": "SPEAKER_01",
                "text": "Jag har redan startat om två gånger.",
                "start": 0.0,
                "end": 3.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 3.5, "end": 5.0},
            {
                "speaker": "SPEAKER_01",
                "text": "Ja, två gånger som jag sa.",
                "start": 5.5,
                "end": 8.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 8.5, "end": 10.0},
        ],
        role_map=rmap,
    )
    clos = analyze_call_closure(
        [
            {
                "speaker": "SPEAKER_01",
                "text": "Jag har redan startat om två gånger.",
                "start": 0.0,
                "end": 3.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 3.5, "end": 5.0},
            {
                "speaker": "SPEAKER_01",
                "text": "Ja, två gånger som jag sa.",
                "start": 5.5,
                "end": 8.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 8.5, "end": 10.0},
        ],
        role_map=rmap,
        control_result=ctrl,
    )
    local_ctx = build_holistic_control_context({"conversation_control": ctrl, "call_closure": clos})
    serialized_ctx = json.dumps(local_ctx, ensure_ascii=False)
    assert "Har du startat om" not in serialized_ctx
    assert "två gånger" not in serialized_ctx
    assert local_ctx["conversation_control"]["repeated_question_review"] is True

    # Guardrail blocks LLM suppression of loop & confirmed_resolved override, rejects ungrounded ref
    results = {"conversation_control": ctrl, "call_closure": clos}
    llm_attempt = {
        "conversation_control_enrichment": {
            "dimension_notes": ["Anteckning från modell."],
            "suppress_repeated_question_review": True,
            "evidence_refs": [{"turn_id": "t2", "role": "agent", "quote": "Påhittat citat"}],
        },
        "call_closure_enrichment": {
            "summary_note": "Bör ej accepteras utan giltigt belägg.",
            "resolution_status_suggestion": "confirmed_resolved",
            "normal_closing_suggestion": "passed",
            "evidence_refs": [{"turn_id": "t2", "role": "agent", "quote": "Har du startat om?"}],
        },
    }
    reconcile_control_and_closure_with_llm(
        results,
        llm_attempt,
        segments=[
            {
                "speaker": "SPEAKER_01",
                "text": "Jag har redan startat om två gånger.",
                "start": 0.0,
                "end": 3.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 3.5, "end": 5.0},
            {
                "speaker": "SPEAKER_01",
                "text": "Ja, två gånger som jag sa.",
                "start": 5.5,
                "end": 8.0,
            },
            {"speaker": "SPEAKER_00", "text": "Har du startat om?", "start": 8.5, "end": 10.0},
        ],
        role_map=rmap,
    )
    ctrl_enr = results["conversation_control"]["llm_enrichment"]
    assert "llm_cannot_suppress_repeated_question_review" in ctrl_enr["guardrail_rejections"]
    assert "evidence_verification_failed" in ctrl_enr["guardrail_rejections"]
    assert ctrl_enr["accepted_notes"] == []

    clos_enr = results["call_closure"]["llm_enrichment"]
    assert (
        "llm_cannot_confirm_resolved_with_open_need_or_non_normal_ending"
        in clos_enr["guardrail_rejections"]
    )
    assert clos_enr["resolution_status_suggestion"] is None
    assert len(clos_enr["verified_refs"]) == 1

    # Redacted quote verification when meta.anonymized=True
    results_pii = {"conversation_control": ctrl, "call_closure": clos}
    reconcile_control_and_closure_with_llm(
        results_pii,
        {
            "conversation_control_enrichment": {
                "dimension_notes": ["PII-säkrad anteckning"],
                "evidence_refs": [
                    {
                        "turn_id": "t1",
                        "role": "customer",
                        "quote": "Mitt nummer är [REDACTED_PHONE].",
                    }
                ],
            }
        },
        segments=[
            {
                "speaker": "SPEAKER_01",
                "text": "Mitt nummer är 070-1234567.",
                "start": 0.0,
                "end": 3.0,
            }
        ],
        role_map=rmap,
        profile_name="coaching_support_v2",
    )
    # Without anonymized=True raw placeholder does not verify; WITH anonymized=True it verifies
    assert results_pii["conversation_control"]["llm_enrichment"]["verified_refs"] == []
    reconcile_control_and_closure_with_llm(
        results_pii,
        {
            "meta": {"anonymized": True},
            "conversation_control_enrichment": {
                "dimension_notes": ["PII-säkrad anteckning"],
                "evidence_refs": [
                    {
                        "turn_id": "t1",
                        "role": "customer",
                        "quote": "Mitt nummer är [REDACTED_PHONE].",
                    }
                ],
            },
        },
        segments=[
            {
                "speaker": "SPEAKER_01",
                "text": "Mitt nummer är 070-1234567.",
                "start": 0.0,
                "end": 3.0,
            }
        ],
        role_map=rmap,
        profile_name="coaching_support_v2",
    )
    assert len(results_pii["conversation_control"]["llm_enrichment"]["verified_refs"]) == 1

    # Single holistic call cache isolation (Mistral + Groq)
    hashes: list[str] = []

    class _StubClient:
        def structured_chat(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            hashes.append(str(kwargs.get("transcript_hash")))
            return {
                "trajectory": {
                    "points": [],
                    "customer_sentiment_slope": 0.0,
                    "escalation_events": [],
                    "summary": "ok",
                },
                "refined_aspects": [],
                "root_cause": {
                    "primary_cause": "ok",
                    "contributing_factors": [],
                    "evidence_spans": [],
                    "customer_unresolved": False,
                },
                "actionable_summary": {
                    "problem": "ok",
                    "resolution_attempts": [],
                    "final_customer_state": "ok",
                    "recommendations_for_qa": [],
                    "risk_level": "low",
                },
                "agent_assessment": {
                    "empathy_score": 0.7,
                    "strengths": [],
                    "weaknesses": [],
                    "evidence_spans": [],
                },
                "emotion_trajectory": [],
            }, {"cost_usd": 0.0, "cached": False}

    m = ConversationMistralAnalyzer(client=_StubClient(), model="stub-m")
    m.analyze_full_conversation(segs, role_map=rmap)
    m.analyze_full_conversation(
        segs,
        role_map=rmap,
        tasks=[
            *ConversationMistralAnalyzer.SUPPORTED_TASKS,
            "conversation_control",
            "call_closure",
        ],
        local_results={"conversation_control": ctrl, "call_closure": clos},
    )
    assert len(hashes) == 2 and hashes[0] != hashes[1]

    g = GroqAnalyzer(model="stub-g", api_key="k")
    assert "conversation_control" not in g.SUPPORTED_TASKS
    assert "conversation_control" in g.OPTIONAL_COACHING_TASKS


def test_api_pipeline_opt_in_contract(monkeypatch) -> None:
    # Fas 02: explicit v2 profile now follows the same rollout gate as the
    # ordinary path, so the opt-in contract test runs with an approved
    # active rollout (mode=active + approved profile + decision record).
    monkeypatch.setenv("SENTIMENT_COACHING_V2_MODE", "active")
    monkeypatch.setenv("SENTIMENT_COACHING_V2_APPROVED_PROFILES", "coaching_support_v2")
    monkeypatch.setenv("SENTIMENT_COACHING_V2_DECISION_REF", "decision:test-opt-in")
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setattr(
        "src.analysis.sentiment.SentimentAnalyzer.analyze",
        lambda self, ctx: [{"label": "neutral", "score": 0.9} for _ in (ctx.segments or [])],
    )
    monkeypatch.setattr(
        "src.intent.IntentClassifier.classify_batch",
        lambda self, texts: [("other", 0.5) for _ in texts],
    )
    monkeypatch.setattr(
        "src.pipeline.apply_early_pii_redaction",
        lambda segs, *, profile_name: (segs, None),
    )

    holistic_tasks_called: list[str] = []

    class _FakeLLMClient:
        def structured_chat(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            task_name = str(kwargs.get("task_name") or "")
            holistic_tasks_called.append(task_name)
            if task_name != "full_holistic_call_analysis":
                return {
                    "score": 0.9,
                    "passed": True,
                    "evidence_refs": [
                        {
                            "turn_id": "t2",
                            "role": "agent",
                            "quote": "Prova att logga in nu.",
                        }
                    ],
                    "reason": "ok",
                }, {"cached": False, "cost_usd": 0.0}
            return {
                "trajectory": {
                    "points": [],
                    "customer_sentiment_slope": 0.0,
                    "escalation_events": [],
                    "summary": "ok",
                },
                "refined_aspects": [],
                "root_cause": {
                    "primary_cause": "ok",
                    "contributing_factors": [],
                    "evidence_spans": [],
                    "customer_unresolved": False,
                },
                "actionable_summary": {
                    "problem": "ok",
                    "resolution_attempts": [],
                    "final_customer_state": "ok",
                    "recommendations_for_qa": [],
                    "risk_level": "low",
                },
                "agent_assessment": {
                    "empathy_score": 0.8,
                    "strengths": [],
                    "weaknesses": [],
                    "evidence_spans": [],
                },
                "emotion_trajectory": [],
                "conversation_control_enrichment": {
                    "dimension_notes": ["Enkelt ärende löst efter bekräftelse."],
                    "evidence_refs": [
                        {
                            "turn_id": "t3",
                            "role": "customer",
                            "quote": "Nu fungerar det, jag är inne.",
                        }
                    ],
                },
                "call_closure_enrichment": {
                    "summary_note": "Kunden bekräftade innan avslut.",
                    "evidence_refs": [
                        {
                            "turn_id": "t3",
                            "role": "customer",
                            "quote": "Nu fungerar det, jag är inne.",
                        }
                    ],
                },
            }, {"cached": False, "cost_usd": 0.001}

    monkeypatch.setattr(
        "src.llm.client_factory.resolve_llm_client",
        lambda provider, *, model=None, api_key=None, config=None: ResolvedLLMClient(
            provider=provider or "openrouter",
            model=model or "stub-model",
            client=_FakeLLMClient(),
            local=False,
        ),
    )

    client = TestClient(create_app())
    cases = _load_cases()
    raw_segs21, _ = _segments_and_roles_for_case(cases["K21"])
    segs21 = [
        {
            **s,
            "speaker": "agent" if s["speaker"] == "SPEAKER_00" else "customer",
        }
        for s in raw_segs21
    ]

    # Default `support` profile must NOT include conversation_control or call_closure
    resp_default = client.post(
        "/analyze_pipeline",
        json={"segments": segs21, "profile": "support", "use_mistral_llm": False},
    )
    assert resp_default.status_code == 200
    ar_default = resp_default.json()["analyzer_results"]
    assert ar_default["conversation_control"] is None
    assert ar_default["call_closure"] is None

    # Opt-in `coaching_support_v2` profile populates typed control/closure + single-call enrichment
    # Append one segment (>=6) so deep holistic path activates without adding another LLM call
    segs_deep = [
        *segs21,
        {"speaker": "agent", "text": "Tack för att du ringde!", "start": 20.0, "end": 22.0},
    ]
    resp_v2 = client.post(
        "/analyze_pipeline",
        json={"segments": segs_deep, "profile": "coaching_support_v2", "use_mistral_llm": True},
    )
    assert resp_v2.status_code == 200
    assert [t for t in holistic_tasks_called if t == "full_holistic_call_analysis"] == [
        "full_holistic_call_analysis"
    ]
    assert not any("control" in t or "closure" in t for t in holistic_tasks_called)
    body_v2 = resp_v2.json()
    ctrl_typed = ConversationControlResult.model_validate(
        body_v2["analyzer_results"]["conversation_control"]
    )
    clos_typed = CallClosureResult.model_validate(body_v2["analyzer_results"]["call_closure"])
    assert ctrl_typed.needs_count == 1
    assert ctrl_typed.llm_enrichment is not None
    assert len(ctrl_typed.llm_enrichment["verified_refs"]) == 1
    assert clos_typed.confirmed_resolved is True
    assert clos_typed.normal_closing_status == "passed"
    assert build_analyzer_results(body_v2["results"]).call_closure is not None

    # Generic SPEAKER_00/01 labels without verified role map stay fail-closed (`not_evaluable`)
    resp_unverified = client.post(
        "/analyze_pipeline",
        json={"segments": raw_segs21, "profile": "coaching_support_v2", "use_mistral_llm": False},
    )
    assert resp_unverified.status_code == 200
    ctrl_unverified = ConversationControlResult.model_validate(
        resp_unverified.json()["analyzer_results"]["conversation_control"]
    )
    assert ctrl_unverified.status == "not_evaluable"
    assert "verifierad talarroll (telefonist)" in ctrl_unverified.what_is_missing
