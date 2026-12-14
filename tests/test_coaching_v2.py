"""Tests for PR 06 `coaching_v2` backend assembler, API schema, and pipeline integration."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from src.analysis.deep_path import unavailable_payload
from src.api.app import create_app
from src.api.schemas import CoachingV2Result, build_analyzer_results
from src.coaching_v2 import build_coaching_v2
from src.llm.client_factory import ResolvedLLMClient
from src.llm.schemas import adapt_historical_call_llm_output


def _sample_segments() -> list[dict[str, Any]]:
    return [
        {
            "speaker": "customer",
            "text": "När får jag besked om fakturan?",
            "properties": {"turn_id": "t1", "timing_known": False},
        },
        {
            "speaker": "agent",
            "text": "Jag återkommer.",
            "properties": {"turn_id": "t2", "timing_known": False},
        },
        {
            "speaker": "customer",
            "text": "Men när då?",
            "properties": {"turn_id": "t3", "timing_known": False},
        },
    ]


def test_build_coaching_v2_k17_unavailable_local_does_not_hide_verified_llm() -> None:
    segs = [
        {"speaker": "customer", "text": "Vem hör av sig?", "start": 0.0, "end": 2.0},
        {"speaker": "agent", "text": "Jag ringer dig i morgon.", "start": 2.5, "end": 5.0},
    ]
    results = {
        "actionable_coaching": unavailable_payload("actionable_coaching"),
        "agent_assessment": {
            "empathy_score": 0.7,
            "strengths": [],
            "weaknesses": ["Saknar exakt klockslag."],
            "evidence_spans": [],
            "specific_coaching_recommendations": [
                {
                    "category": "followup",
                    "priority": "low",
                    "observation": "Lågprioriterat verifierat råd.",
                    "evidence_refs": [
                        {
                            "turn_id": "t2",
                            "role": "agent",
                            "quote": "Jag ringer dig i morgon.",
                            "start": 2.5,
                            "end": 5.0,
                            "timing_source": "segment_fallback",
                            "segment_indices": [1],
                        }
                    ],
                    "reviewed_range": [],
                    "exercise": "Lägg till reservkanal.",
                    "follow_up_metric": "pending_with_channel",
                    "source": "llm",
                    "review_status": "pending",
                    "verified": True,
                },
                {
                    "category": "ownership",
                    "priority": "high",
                    "observation": "Tidsram saknar klockslag.",
                    "evidence_refs": [
                        {
                            "turn_id": "t2",
                            "role": "agent",
                            "quote": "Jag ringer dig i morgon.",
                            "start": 2.5,
                            "end": 5.0,
                            "timing_source": "segment_fallback",
                            "segment_indices": [1],
                        }
                    ],
                    "reviewed_range": [],
                    "exercise": "Lägg till exakt klockslag.",
                    "follow_up_metric": "pending_with_verified_timeframe",
                    "source": "llm",
                    "review_status": "pending",
                    "verified": True,
                },
            ],
            "rejected_recommendations": [{"index": 1, "reason": "wrong_speaker_role"}],
            "source": "llm",
        },
        "llm": {"llm_used": True, "meta": {"llm_used": True}},
        "llm_telemetry": {
            "llm_calls": 1,
            "rejected_recommendations_count": 1,
            "rejection_reasons": ["wrong_speaker_role"],
        },
        "qa": {
            "status": "evaluated",
            "resolution_status": "pending",
            "resolution_owner": True,
            "resolution_timeframe": False,
            "criteria_results": [
                {"id": "closing", "status": "failed", "evidence_spans": []},
            ],
        },
    }

    payload = build_coaching_v2(results, segments=segs)
    typed = build_analyzer_results({"coaching_v2": payload}).coaching_v2
    assert isinstance(typed, CoachingV2Result)
    assert typed.local_coaching_status == "unavailable"
    assert typed.llm_status == "verified"
    assert len(typed.verified_llm_recommendations) == 2
    # Sorted high before low
    assert [r.priority for r in typed.verified_llm_recommendations] == ["high", "low"]
    assert typed.verified_llm_recommendations[0].id == "llm-1"
    assert typed.verified_llm_recommendations[0].evidence_refs[0].turn_id == "t2"
    # Never fabricate strengths when verified agent evidence spans are absent
    assert typed.strengths == []
    # Rule observation for pending missing timeframe still produced
    assert "pending_missing_timeframe" in {o.rule_id for o in typed.local_observations}
    lim_codes = {lim.code for lim in typed.limitations}
    assert {"local_coaching_unavailable", "rejected_llm_recommendations"} <= lim_codes


def test_build_coaching_v2_legacy_unverified_and_schema_tampering_never_promoted() -> None:
    legacy_adapted = adapt_historical_call_llm_output(
        {
            "agent_assessment": {
                "empathy_score": 0.6,
                "specific_coaching_recommendations": [
                    {
                        "recommendation": "Gammal rekommendation utan PR 04-verifiering.",
                        "priority": "high",
                    }
                ],
            }
        }
    )
    results = {
        "agent_assessment": legacy_adapted["agent_assessment"],
        "actionable_coaching": {
            "coaching_insights": [
                {
                    "rule_id": "low_empathy",
                    "priority": "high",
                    "recommendation": "Empatin under 50 – träna validerande fraser tidigt.",
                    "evidence": 40,
                }
            ],
            "top_recommendation": "Empatin under 50 – träna validerande fraser tidigt.",
            "insight_count": 1,
        },
        "llm": {"llm_used": True, "meta": {"llm_used": True}},
    }

    typed = build_analyzer_results(results).coaching_v2
    assert typed is not None
    assert typed.verified_llm_recommendations == []
    assert typed.legacy_unverified_count == 1
    assert typed.llm_status == "legacy_unverified"
    assert typed.local_coaching_status == "available"
    assert typed.local_observations[0].rule_id == "low_empathy"
    assert any(lim.code == "legacy_unverified_recommendations" for lim in typed.limitations)

    # Claiming verified=True without evidence_refs or valid 2-turn range must be rejected.
    tampered = build_coaching_v2(
        {
            "agent_assessment": {
                "specific_coaching_recommendations": [
                    {
                        "category": "ownership",
                        "priority": "high",
                        "observation": "Påhittat verifierat råd.",
                        "evidence_refs": [],
                        "reviewed_range": [],
                        "exercise": "Övning",
                        "follow_up_metric": "metric",
                        "verified": True,
                    }
                ]
            },
            "llm": {"llm_used": True, "meta": {"llm_used": True}},
        }
    )
    assert tampered["verified_llm_recommendations"] == []
    assert tampered["rejected_llm_count"] == 1
    assert "invalid_verified_coaching_schema" in tampered["rejected_llm_reasons"]


def test_build_coaching_v2_strengths_conflicts_and_disabled_reasons() -> None:
    segs = _sample_segments()
    results = {
        "agent_performance": {
            "agent": {
                "status": "evaluated",
                "empathy_score": 0.15,
                "compliance_flags": ["missing_timeframe"],
            }
        },
        "active_listening": {"review_overlap": True},
        "multi_turn_journey": {"resolved": True},
        "derived_call_sentiment": {"label": "positiv", "score": 0.8},
        "override_provenance": [
            {"field": "trajectory", "channel_diversity_ok": False},
        ],
        "qa": {
            "status": "evaluated",
            "passed": False,
            "resolution_status": "unresolved",
            "criteria_results": [
                {
                    "id": "empathy",
                    "description": "Visar empati och förståelse",
                    "status": "passed",
                    "evidence_spans": [
                        {
                            "text": "Jag återkommer.",
                            "speaker_role": "agent",
                            "turn_index": 1,
                        }
                    ],
                }
            ],
        },
        "agent_assessment": {
            "empathy_score": 0.85,
            "strengths": ["Bekräftar kundens fråga snabbt."],
            "evidence_spans": [
                {
                    "text": "Jag återkommer.",
                    "speaker_role": "agent",
                    "turn_id": "t2",
                    "turn_index": 1,
                }
            ],
            "specific_coaching_recommendations": [],
            "source": "llm",
        },
        "llm": {
            "llm_used": True,
            "agent_assessment": {"empathy_score": 0.85},
            "meta": {"llm_used": True},
        },
        "llm_telemetry": {"llm_calls": 1},
    }

    typed = build_analyzer_results(
        {"coaching_v2": build_coaching_v2(results, segments=segs)}
    ).coaching_v2
    assert typed is not None
    assert len(typed.strengths) == 1
    assert typed.strengths[0].source == "llm"
    assert typed.strengths[0].evidence_refs[0].turn_id == "t2"

    conflict_codes = {c.code for c in typed.conflicting_signals}
    assert conflict_codes == {
        "empathy_local_vs_llm_divergence",
        "resolution_vs_journey_conflict",
        "sentiment_vs_qa_conflict",
        "override_low_channel_diversity",
    }
    obs_rules = {o.rule_id for o in typed.local_observations}
    assert {"overlap_review_needed", "agent_compliance_flag"} <= obs_rules

    # LLM off / blocked / CCP failure / not_evaluable
    for reason, expected_status in (
        ("llm_disabled", "disabled"),
        ("ccp_failed", "unavailable"),
        ("no_credentials", "unavailable"),
        ("llm_error", "unavailable"),
    ):
        off = build_coaching_v2(
            {
                "llm": {
                    "llm_used": False,
                    "meta": {"llm_used": False, "llm_fallback_reason": reason},
                },
                "qa": {"status": "not_evaluable", "criteria_results": []},
                "agent_performance": {"agent": {"status": "not_evaluable"}},
            },
            segments=segs,
        )
        assert off["llm_used"] is False
        assert off["llm_status"] == expected_status
        codes = {lim["code"] for lim in off["limitations"]}
        assert {"llm_disabled_or_not_used", "qa_not_evaluable"} <= codes


def test_pipeline_endpoint_emits_coaching_v2_for_k11_k14_k17_and_llm_off(monkeypatch) -> None:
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
    client = TestClient(create_app())

    # 1) Explicit LLM disabled -> honest disabled limitation, no verified recs
    resp_off = client.post(
        "/analyze_pipeline",
        json={
            "segments": _sample_segments(),
            "profile": "callcenter",
            "use_mistral_llm": False,
        },
    )
    assert resp_off.status_code == 200
    v2_off = CoachingV2Result.model_validate(resp_off.json()["analyzer_results"]["coaching_v2"])
    assert v2_off.llm_used is False
    assert v2_off.llm_status == "disabled"
    assert v2_off.verified_llm_recommendations == []
    assert any(lim.code == "llm_disabled_or_not_used" for lim in v2_off.limitations)

    # 2) Stubbed LLM via OpenRouterClient returning K11/K17 mix (1 valid t2, 1 invalid t1)
    class _FakeOpenRouter:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def structured_chat(self, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            payload = {
                "trajectory": {
                    "points": [
                        {"turn": 0, "sentiment": 0.0, "primary_emotion": "neutral", "score": 0.6}
                    ],
                    "customer_sentiment_slope": 0.0,
                    "escalation_events": [],
                    "summary": "Kund inväntar tidsram för återkoppling.",
                },
                "refined_aspects": [],
                "root_cause": {
                    "primary_cause": "Oklar återkopplingstid",
                    "contributing_factors": [],
                    "evidence_spans": [],
                    "customer_unresolved": True,
                },
                "actionable_summary": {
                    "problem": "Saknad tidsram",
                    "resolution_attempts": ["Utlovat återkoppling"],
                    "final_customer_state": "Osäker",
                    "recommendations_for_qa": [],
                    "risk_level": "medium",
                },
                "agent_assessment": {
                    "empathy_score": 0.65,
                    "compliance_flags": [],
                    "strengths": [],
                    "weaknesses": ["Saknar klockslag i återkoppling."],
                    "evidence_spans": [],
                    "specific_coaching_recommendations": [
                        {
                            "category": "ownership",
                            "priority": "high",
                            "observation": "Telefonisten tar ansvar utan konkret tidsram.",
                            "evidence_refs": [
                                {"turn_id": "t2", "role": "agent", "quote": "Jag återkommer."}
                            ],
                            "reviewed_range": ["t1", "t3"],
                            "alternative": "Jag återkommer senast kl 15 i morgon.",
                            "potential_impact": "Färre följdsamtal.",
                            "exercise": "Ange alltid ansvarig, kontaktväg och klockslag.",
                            "follow_up_metric": "pending_with_verified_timeframe",
                        },
                        {
                            "category": "ownership",
                            "priority": "low",
                            "observation": "Felaktig talartilldelning från K11.",
                            "evidence_refs": [
                                {
                                    "turn_id": "t1",
                                    "role": "agent",
                                    "quote": "När får jag besked om fakturan?",
                                }
                            ],
                            "exercise": "Bör avvisas.",
                            "follow_up_metric": "rejected_case",
                        },
                    ],
                },
                "emotion_trajectory": [],
            }
            return payload, {"cached": False, "cost_usd": 0.002}

    fake_client = _FakeOpenRouter()
    monkeypatch.setattr(
        "src.llm.client_factory.resolve_llm_client",
        lambda provider, *, model=None, api_key=None, config=None: ResolvedLLMClient(
            provider=provider or "openrouter",
            model=model or "stub-model",
            client=fake_client,
            local=False,
        ),
    )

    segs_six = [
        {
            "speaker": "customer",
            "text": "När får jag besked om fakturan?",
            "start": 0.0,
            "end": 2.0,
        },
        {"speaker": "agent", "text": "Jag återkommer.", "start": 2.5, "end": 4.0},
        {"speaker": "customer", "text": "Men när då?", "start": 4.5, "end": 6.0},
        {
            "speaker": "agent",
            "text": "Jag kontrollerar detta i systemet.",
            "start": 6.5,
            "end": 8.0,
        },
        {
            "speaker": "customer",
            "text": "Okej jag förstår inte riktigt.",
            "start": 8.5,
            "end": 10.0,
        },
        {"speaker": "agent", "text": "Tack för tålamodet.", "start": 10.5, "end": 12.0},
    ]

    resp_live = client.post(
        "/analyze_pipeline",
        json={
            "segments": segs_six,
            "profile": "callcenter",
            "use_mistral_llm": True,
            "selected_analyzers": ["role", "sentiment", "qa"],
        },
    )
    assert resp_live.status_code == 200
    body = resp_live.json()
    v2_live = CoachingV2Result.model_validate(body["analyzer_results"]["coaching_v2"])
    assert v2_live.llm_used is True
    assert v2_live.llm_status == "verified"
    assert len(v2_live.verified_llm_recommendations) == 1
    assert v2_live.verified_llm_recommendations[0].evidence_refs[0].turn_id == "t2"
    assert v2_live.rejected_llm_count == 1
    assert v2_live.strengths == []
    # Raw rejected customer quote from the rejected item is never exposed in rejected reasons.
    raw_rejected_str = json.dumps(v2_live.rejected_llm_reasons, ensure_ascii=False)
    assert "När får jag besked" not in raw_rejected_str
    lim_codes = {lim.code for lim in v2_live.limitations}
    assert {"local_coaching_unavailable", "rejected_llm_recommendations"} <= lim_codes
