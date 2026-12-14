from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from src.core.errors import LLMError
from src.llm.groq_analyzer import GroqAnalyzer
from src.llm.mistral_analyzer import ConversationMistralAnalyzer
from src.llm.response_validation import (
    validate_call_llm_response,
    validate_coaching_recommendations,
    validate_qa_llm_judgment,
)


def _valid_rec(turn_id: str = "t2", role: str = "agent", quote: str = "Jag återkommer.") -> dict:
    return {
        "category": "ownership",
        "priority": "medium",
        "observation": "Telefonisten tar ansvar men anger ingen tid för återkoppling.",
        "evidence_refs": [
            {
                "turn_id": turn_id,
                "role": role,
                "quote": quote,
                "start": 999.0,
                "end": 1005.0,
                "timing_source": "word_timestamps",
            }
        ],
        "reviewed_range": ["t1", "t2"],
        "alternative": "Jag kontrollerar återkopplingstiden.",
        "potential_impact": "Färre återuppringningar.",
        "exercise": "Ange ansvarig och verifierad tidsram.",
        "follow_up_metric": "pending_with_verified_timeframe",
    }


def test_response_validation_requires_requested_task() -> None:
    with pytest.raises(LLMError) as exc_info:
        validate_call_llm_response(
            {"trajectory": {}},
            tasks=["trajectory", "root_cause"],
            segments=[{"text": "Kunden fick en felaktig faktura."}],
        )
    assert exc_info.value.error_code == "llm_task_coverage_failed"


def test_response_validation_accepts_exact_evidence() -> None:
    result = {
        "root_cause": {
            "primary_cause": "Felaktig faktura",
            "evidence_spans": [{"text": "felaktig faktura", "segment_id": 0}],
        }
    }
    assert (
        validate_call_llm_response(
            result,
            tasks=["root_cause"],
            segments=[{"text": "Jag har fått en felaktig faktura igen."}],
        )
        == result
    )


def test_response_validation_rejects_fabricated_evidence() -> None:
    with pytest.raises(LLMError) as exc_info:
        validate_call_llm_response(
            {
                "agent_assessment": {
                    "evidence_spans": [{"text": "Jag lovar en återbetalning", "segment_id": 0}]
                }
            },
            tasks=["agent_assessment"],
            segments=[{"text": "Jag ska undersöka fakturan."}],
        )
    assert exc_info.value.error_code == "llm_evidence_validation_failed"


def test_coaching_recommendations_validation_and_server_derived_metadata() -> None:
    segments = [
        {"speaker": "customer", "text": "När får jag besked om fakturan?"},
        {"speaker": "agent", "text": "Jag\u00a0  återkommer."},
    ]
    role_map = {"agent": "agent", "customer": "customer"}
    valid = _valid_rec(turn_id="t2", role="agent", quote="jag   återkommer.")
    partial_wrong_turn = _valid_rec(turn_id="t1", role="agent", quote="När får jag besked")
    partial_empty = {}

    accepted, rejected = validate_coaching_recommendations(
        [valid, partial_wrong_turn, partial_empty],
        segments=segments,
        role_map=role_map,
    )
    assert len(accepted) == 1
    assert len(rejected) == 2
    assert {r["reason"] for r in rejected} == {
        "wrong_speaker_role",
        "empty_or_invalid_recommendation",
    }
    ref = accepted[0]["evidence_refs"][0]
    assert ref["turn_id"] == "t2"
    assert ref["role"] == "agent"
    assert ref["start"] is None and ref["end"] is None
    assert ref["timing_source"] == "missing"
    assert accepted[0]["verified"] is True
    assert accepted[0]["review_status"] == "pending"


def test_ambiguous_repeated_quotes_rejected_unanchored_but_accepted_with_turn_id() -> None:
    segments = [
        {"speaker": "agent", "text": "Hej."},
        {"speaker": "agent", "text": "Hej."},
    ]
    role_map = {"agent": "agent"}

    ok_ambig, _, _, err_ambig = validate_qa_llm_judgment(
        {"score": 0.9, "passed": True, "evidence": ["Hej."], "reason": "Hälsade"},
        segments=segments,
        role_map=role_map,
        target_role="agent",
    )
    assert ok_ambig is False
    assert err_ambig == "ambiguous_quote"

    ok_anchored, quotes, spans, err_anchored = validate_qa_llm_judgment(
        {
            "score": 0.9,
            "passed": True,
            "evidence_refs": [{"turn_id": "t2", "role": "agent", "quote": "Hej."}],
            "evidence": ["Hej."],
            "reason": "Hälsade",
        },
        segments=segments,
        role_map=role_map,
        target_role="agent",
    )
    assert ok_anchored is True and err_anchored is None
    assert quotes == ["Hej."]
    assert spans[0]["turn_id"] == "t2"


def test_customer_only_evidence_rejected_while_omission_range_allowed() -> None:
    segments = [
        {"speaker": "customer", "text": "Jag förstår inte varför fakturan är dubbel."},
        {"speaker": "agent", "text": "Jag ska titta på det."},
        {"speaker": "customer", "text": "Det står fortfarande fel."},
    ]
    role_map = {"agent": "agent", "customer": "customer"}

    customer_only = _valid_rec(turn_id="t1", role="customer", quote="varför fakturan är dubbel")
    omission_valid = {
        "category": "empathy",
        "priority": "high",
        "observation": "Agenten hoppade över att bekräfta kundens osäkerhet i inledningen.",
        "evidence_refs": [],
        "reviewed_range": ["t1", "t2"],
        "alternative": "Jag förstår att det ser konstigt ut med två belopp.",
        "exercise": "Bekräfta kundens fråga före felsökning.",
        "follow_up_metric": "empathy_on_frustration",
    }
    omission_bad_range = {
        **omission_valid,
        "reviewed_range": ["t3", "t1"],
    }

    accepted, rejected = validate_coaching_recommendations(
        [customer_only, omission_valid, omission_bad_range],
        segments=segments,
        role_map=role_map,
    )
    assert len(accepted) == 1
    assert accepted[0]["category"] == "empathy"
    assert accepted[0]["evidence_refs"] == []
    assert accepted[0]["reviewed_range"] == ["t1", "t2"]
    assert {r["reason"] for r in rejected} == {
        "customer_only_evidence_for_agent_coaching",
        "invalid_omission_range",
    }


def test_unicode_nfc_normalization_matches_without_stemming() -> None:
    nfd_turn = "A\u030aterkommer i dag."
    segments = [{"speaker": "agent", "text": nfd_turn}]
    accepted, rejected = validate_coaching_recommendations(
        [_valid_rec(turn_id="t1", role="agent", quote="återkommer  i dag.")],
        segments=segments,
        role_map={"agent": "agent"},
    )
    assert len(accepted) == 1 and not rejected


def test_mistral_and_groq_revalidate_fresh_and_cached_without_extra_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    segments = [
        {"speaker": "customer", "text": "Vem hör av sig?"},
        {"speaker": "agent", "text": "Jag ringer dig i morgon."},
    ]
    role_map = {"agent": "agent", "customer": "customer"}
    raw_llm_payload = {
        "agent_assessment": {
            "empathy_score": 0.6,
            "compliance_flags": [],
            "strengths": [],
            "weaknesses": [],
            "evidence_spans": [],
            "specific_coaching_recommendations": [
                _valid_rec(turn_id="t2", role="agent", quote="Jag ringer dig i morgon."),
                _valid_rec(turn_id="t1", role="agent", quote="Vem hör av sig?"),
            ],
        },
        "meta": {},
    }

    fake_openrouter = MagicMock()
    fake_openrouter.structured_chat.return_value = (
        raw_llm_payload,
        {"cached": True, "cost_usd": 0.0},
    )
    caplog.set_level(logging.WARNING)
    m_out = ConversationMistralAnalyzer(
        client=fake_openrouter, model="stub-m"
    ).analyze_full_conversation(
        segments=segments,
        role_map=role_map,
        tasks=["agent_assessment"],
    )
    assert fake_openrouter.structured_chat.call_count == 1
    assert len(m_out["agent_assessment"]["specific_coaching_recommendations"]) == 1
    assert len(m_out["agent_assessment"]["rejected_recommendations"]) == 1
    assert "Vem hör av sig" not in caplog.text

    fake_groq = MagicMock()
    raw_groq_payload = {
        "agent_assessment": {
            "empathy_score": 0.6,
            "compliance_flags": [],
            "strengths": [],
            "weaknesses": [],
            "evidence_spans": [],
            "specific_coaching_recommendations": [
                _valid_rec(turn_id="t2", role="agent", quote="Jag ringer dig i morgon."),
                _valid_rec(turn_id="t1", role="agent", quote="Vem hör av sig?"),
            ],
        },
        "meta": {},
    }
    fake_groq.structured_chat.return_value = (raw_groq_payload, {"cached": False, "cost_usd": 0.01})
    g_out = GroqAnalyzer(
        client=fake_groq, model="stub-g", groq_eu_residency=True
    ).analyze_full_conversation(
        segments=segments,
        role_map=role_map,
        tasks=["agent_assessment"],
        anonymize_before_llm=True,
    )
    assert fake_groq.structured_chat.call_count == 1
    assert g_out["meta"]["llm_calls"] == 1
    assert len(g_out["agent_assessment"]["specific_coaching_recommendations"]) == 1


def test_pii_redaction_failure_blocks_mistral_client_directly() -> None:
    fake_client = MagicMock()
    analyzer = ConversationMistralAnalyzer(client=fake_client, model="stub-m")
    with patch("src.llm.mistral_analyzer.redact_segments", side_effect=RuntimeError("boom")):
        out = analyzer.analyze_full_conversation(
            segments=[{"speaker": "customer", "text": "19900101-1234"}],
            role_map={"customer": "customer"},
            profile_name="callcenter",
        )
    assert out["fallback"] is True
    assert out["meta"]["fallback_reason"] == "pii_redaction_failed"
    assert fake_client.structured_chat.call_count == 0
