"""Tests for Fas 4.2 compliance QA scoring."""

from __future__ import annotations

from unittest.mock import patch

from src.compliance_qa import QAScorer, _score_with_llm_if_needed, load_scorecard
from src.core.models import Segment

SEGMENTS = [
    {"speaker": "SPEAKER_1", "text": "Hej och välkommen till kundtjänst, hur kan jag hjälpa dig?"},
    {"speaker": "SPEAKER_0", "text": "Min faktura är fel, jag är frustrerad."},
    {"speaker": "SPEAKER_1", "text": "Jag förstår och beklagar besväret. Jag kollar direkt."},
]

ROLE_MAP = {"SPEAKER_0": "customer", "SPEAKER_1": "agent"}


class TestComplianceQA:
    def test_unknown_speaker_is_not_a_failed_agent(self) -> None:
        from src.alerting import run_alerts_on_results

        qa = QAScorer().score_conversation([{"speaker": "UNKNOWN", "text": "Okej."}])
        assert qa.status == "not_evaluable"
        assert qa.overall_qa_score is None and qa.passed is None
        assert qa.coverage == 0
        assert not qa.passed_criteria and not qa.failed_criteria
        assert all(c.score is None and c.passed is None for c in qa.criteria_results)
        assert run_alerts_on_results({"qa": qa.model_dump()}) == []

    def test_local_score_excludes_unavailable_criteria(self) -> None:
        qa = QAScorer().score_conversation(SEGMENTS, role_map=ROLE_MAP)
        assert 0 < qa.coverage < 1
        assert "resolution" in qa.not_evaluable_criteria
        assert not set(qa.not_evaluable_criteria).intersection(
            qa.failed_criteria + qa.passed_criteria
        )

    def test_unrelated_flag_cannot_supply_missing_evidence(self) -> None:
        """A missing greeting says nothing about promises or tone."""
        qa = QAScorer().score_conversation(
            SEGMENTS,
            role_map=ROLE_MAP,
            local_signals={"agent_assessment": {"compliance_flags": ["missing_greeting"]}},
        )
        assert "tone_professional" in qa.not_evaluable_criteria

    def test_zero_speaker_support_cannot_supply_agent_evidence(self) -> None:
        """A stale agent label with zero support must not affect scoring."""
        qa = QAScorer().score_conversation(
            [{"speaker": "agent", "speaker_confidence": 0.0, "text": "Hej!"}]
        )
        assert qa.status == "not_evaluable"

    def test_customer_words_in_shared_segment_cannot_earn_agent_empathy(self) -> None:
        """AUD-01: dominant segment speaker must not credit customer's words."""
        segments = [
            {
                "speaker": "SPEAKER_00",
                "speaker_confidence": 1.0,
                "text": "Hej jag beklagar",
                "words": [
                    {"word": "Hej", "speaker": "SPEAKER_00", "speaker_confidence": 1.0},
                    {"word": "jag", "speaker": "SPEAKER_01", "speaker_confidence": 1.0},
                    {"word": "beklagar", "speaker": "SPEAKER_01", "speaker_confidence": 1.0},
                ],
            }
        ]
        qa = QAScorer().score_conversation(
            segments, role_map={"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
        )
        empathy = next(c for c in qa.criteria_results if c.id == "empathy")
        assert empathy.passed is not True
        assert not any("beklagar" in ev for ev in empathy.evidence)

    def test_agent_words_in_shared_segment_still_earn_empathy(self) -> None:
        """AUD-01 control: agent's own empathy words in a shared segment count."""
        segments = [
            {
                "speaker": "SPEAKER_01",
                "speaker_confidence": 1.0,
                "text": "Hej jag beklagar",
                "words": [
                    {"word": "Hej", "speaker": "SPEAKER_01", "speaker_confidence": 1.0},
                    {"word": "jag", "speaker": "SPEAKER_00", "speaker_confidence": 1.0},
                    {"word": "beklagar", "speaker": "SPEAKER_00", "speaker_confidence": 1.0},
                ],
            }
        ]
        qa = QAScorer().score_conversation(
            segments, role_map={"SPEAKER_00": "agent", "SPEAKER_01": "customer"}
        )
        empathy = next(c for c in qa.criteria_results if c.id == "empathy")
        assert empathy.passed is True

    def test_load_scorecard(self):
        card = load_scorecard("standard_support_v1")
        assert "criteria" in card
        assert card.get("name") or card.get("scorecard_name")

    def test_score_conversation_rule_based(self):
        scorer = QAScorer(scorecard_path="standard_support_v1")
        result = scorer.score_conversation(SEGMENTS, role_map=ROLE_MAP)
        assert 0 <= result.overall_qa_score <= 100
        assert result.risk_level in ("low", "medium", "high", "critical")
        assert len(result.criteria_results) > 0
        assert result.summary_for_coach

    def test_score_with_local_signals(self):
        scorer = QAScorer(scorecard_path="standard_support_v1")
        signals = {
            "agent_performance": {
                "agent": {"empathy_score": 0.8, "compliance_flags": []},
            }
        }
        result = scorer.score_conversation(SEGMENTS, role_map=ROLE_MAP, local_signals=signals)
        assert isinstance(result.passed_criteria, list)
        assert isinstance(result.failed_criteria, list)

    def test_local_signals_boost_empathy_criterion(self):
        scorer = QAScorer(scorecard_path="standard_support_v1")
        base = scorer.score_conversation(SEGMENTS, role_map=ROLE_MAP)
        boosted = scorer.score_conversation(
            SEGMENTS,
            role_map=ROLE_MAP,
            local_signals={"agent_performance": {"agent": {"empathy_score": 0.95}}},
        )
        empathy_base = next(c for c in base.criteria_results if c.id == "empathy")
        empathy_boost = next(c for c in boosted.criteria_results if c.id == "empathy")
        assert empathy_boost.score >= empathy_base.score

    def test_local_compliance_flags_penalize_criteria(self):
        scorer = QAScorer(scorecard_path="standard_support_v1")
        flagged = scorer.score_conversation(
            SEGMENTS,
            role_map=ROLE_MAP,
            local_signals={
                "agent_performance": {"agent": {"compliance_flags": ["unauthorized_promise"]}},
            },
        )
        tone = next(c for c in flagged.criteria_results if c.id == "tone_professional")
        assert tone.score <= 0.4
        assert tone.passed is False

    def test_standard_scorecard_preserves_weights_and_not_applicable_coverage(self) -> None:
        card = load_scorecard("standard_support_v1")
        criteria = card.get("criteria") or []
        assert len(criteria) == 8
        assert sum(float(c["weight"]) for c in criteria) == 100.0
        assert card.get("assessment_method_version") == "qa_closure_resolution_v2"

        qa = QAScorer(scorecard_path="standard_support_v1").score_conversation(
            [
                {"speaker": "customer", "text": "Avsluta mitt abonnemang."},
                {
                    "speaker": "agent",
                    "text": "Hej! Jag har nu avslutat abonnemanget. Jag antecknar ärendet. Behöver du hjälp med något ytterligare?",
                },
                {"speaker": "customer", "text": "Nej, det var allt."},
            ],
            role_map={"agent": "agent", "customer": "customer"},
            local_signals={
                "agent_performance": {
                    "agent": {"metrics_v2": {"empathy": {"status": "not_applicable"}}}
                }
            },
        )
        assert qa.assessment_method_version == "qa_closure_resolution_v2"
        assert "empathy" in qa.not_applicable_criteria
        # Evaluable weight is 100 - 20 (empathy) - 35 (llm criteria) = 45; applicable weight = 80
        assert qa.coverage == 0.562

    def test_llm_resolution_guard_blocks_unresolved_and_incomplete_pending(self) -> None:
        class _OverOptimisticUnresolvedClient:
            def structured_chat(self, **_kwargs):
                return {
                    "score": 0.95,
                    "passed": True,
                    "evidence_refs": [
                        {"turn_id": "t1", "role": "agent", "quote": "Kan du testa igen?"}
                    ],
                    "evidence": ["Kan du testa igen?"],
                    "reason": "Löst",
                }, {"cost_usd": 0.0}

        scorer_unresolved = QAScorer(
            scorecard_path="standard_support_v1",
            analyzer=type("_StubA", (), {"client": _OverOptimisticUnresolvedClient()})(),
        )
        unresolved_qa = scorer_unresolved.score_conversation(
            [
                {"speaker": "agent", "text": "Kan du testa igen?"},
                {
                    "speaker": "customer",
                    "text": "Tack så mycket, men det fungerar fortfarande inte.",
                },
            ],
            role_map={"agent": "agent", "customer": "customer"},
        )
        res_crit = next(c for c in unresolved_qa.criteria_results if c.id == "resolution")
        assert res_crit.passed is False
        assert res_crit.score <= 0.2
        assert unresolved_qa.resolution_status == "unresolved"
        assert unresolved_qa.resolution_confirmed is False
        assert "resolution:unresolved_objection" in unresolved_qa.llm_override_blocked

        class _OverOptimisticPendingClient:
            def structured_chat(self, **_kwargs):
                return {
                    "score": 0.95,
                    "passed": True,
                    "evidence_refs": [
                        {"turn_id": "t2", "role": "agent", "quote": "Jag återkommer."}
                    ],
                    "evidence": ["Jag återkommer."],
                    "reason": "Löst",
                }, {"cost_usd": 0.0}

        scorer_pending = QAScorer(
            scorecard_path="standard_support_v1",
            analyzer=type("_StubB", (), {"client": _OverOptimisticPendingClient()})(),
        )
        pending_no_tf_qa = scorer_pending.score_conversation(
            [
                {"speaker": "customer", "text": "När får jag besked om fakturan?"},
                {"speaker": "agent", "text": "Jag återkommer."},
                {"speaker": "customer", "text": "Men när då?"},
            ],
            role_map={"agent": "agent", "customer": "customer"},
        )
        res_pend = next(c for c in pending_no_tf_qa.criteria_results if c.id == "resolution")
        assert res_pend.passed is False
        assert res_pend.score <= 0.4
        assert pending_no_tf_qa.resolution_status == "pending"
        assert pending_no_tf_qa.resolution_timeframe is False
        assert "resolution:incomplete_pending" in pending_no_tf_qa.llm_override_blocked

    def test_invalid_qa_judgment_is_rejected_without_json_quote_or_retry(self) -> None:
        calls = 0

        class _FabricatingJudgeClient:
            def structured_chat(self, **_kwargs):
                nonlocal calls
                calls += 1
                return {
                    "score": 0.95,
                    "passed": True,
                    "evidence": [],
                    "reason": "Påstådd uppfyllelse",
                }, {"cost_usd": 0.01}

        scorer = QAScorer(
            scorecard={
                "name": "reject_test",
                "version": "1",
                "overall_pass_threshold": 75,
                "criteria": [
                    {
                        "id": "compliance_script",
                        "description": "Script",
                        "weight": 15,
                        "detection_method": "llm",
                    }
                ],
            },
            analyzer=type("_StubC", (), {"client": _FabricatingJudgeClient()})(),
        )
        qa = scorer.score_conversation(
            [
                {"speaker": "customer", "text": "Hej."},
                {"speaker": "agent", "text": "Vad gäller det?"},
            ],
            role_map={"agent": "agent", "customer": "customer"},
        )
        assert calls == 1
        assert qa.status == "not_evaluable"
        assert qa.passed is None
        assert qa.llm_call_count == 1
        assert qa.llm_rejected_judgments == [
            {"criterion": "compliance_script", "reason": "missing_evidence"}
        ]
        crit = qa.criteria_results[0]
        assert crit.status == "not_evaluable"
        assert crit.evidence and "{" not in crit.evidence[0]


class TestPiiSafetyInLlmQaPath:
    """Fas A regression tests: PII redaction must not leak unredacted data to LLM."""

    def test_llm_path_aborts_when_redaction_fails(self):
        """If redact_segments raises, the LLM QA path must NOT send original segments.

        Previously, a redaction failure fell back to the original (unredacted)
        segments and forwarded them to the LLM. That violates the GDPR promise
        of 'redact before LLM'. The fix: return the rule-based result instead
        of calling the LLM with unredacted data.
        """
        criterion = {
            "id": "empathy",
            "description": "Agenten visar empati",
            "detection_method": "llm",
            "weight": 10,
            "keywords": ["beklagar", "förstår"],
        }

        class _FailingClient:
            chat_completion_called = False

            def chat_completion(self, **kwargs):
                self.chat_completion_called = True
                return "{}", {}

        class _StubAnalyzer:
            client = _FailingClient()

        segments_with_pii = [
            {"speaker": "SPEAKER_1", "text": "Kund 4111111111111111 ringde, beklagar besväret."},
        ]

        with patch("src.compliance_qa.redact_segments", side_effect=RuntimeError("redaction boom")):
            sc, pas, ev, spans, llm_used = _score_with_llm_if_needed(
                criterion,
                segments_with_pii,
                role_map={"SPEAKER_1": "agent"},
                analyzer=_StubAnalyzer(),
                profile_name="callcenter",
            )

        # The LLM must NOT have been called with unredacted PII.
        assert _StubAnalyzer.client.chat_completion_called is False  # type: ignore[attr-defined]
        # We fall back to rule-based scoring (no LLM).
        assert llm_used is False
        # Score is still produced (rule-based fallback).
        assert 0.0 <= sc <= 1.0

    def test_llm_path_handles_segment_objects_in_transcript_builder(self):
        """The transcript slice builder must not crash on list[Segment] input.

        Previously the generator at compliance_qa.py:270 called ``s.get(...)``
        unconditionally, which crashes on ``Segment`` objects (no ``.get``)
        when redaction fails and falls back to the original segments.
        """
        criterion = {
            "id": "empathy",
            "description": "Agenten visar empati",
            "detection_method": "llm",
            "weight": 10,
            "keywords": ["beklagar"],
        }

        class _RecordingClient:
            received_user: str = ""

            def chat_completion(self, *, messages, **kwargs):
                self.received_user = messages[-1]["content"]
                return '{"score": 0.8, "passed": true, "evidence": ["beklagar"]}', {}

        class _StubAnalyzer:
            client = _RecordingClient()

        segment_objects = [
            Segment(start=0.0, end=1.0, text="Jag beklagar besväret.", speaker="SPEAKER_1"),
        ]

        # Simulate redaction failure -> falls back to original list[Segment].
        # The transcript builder must handle Segment objects without crashing.
        with patch("src.compliance_qa.redact_segments", side_effect=RuntimeError("redaction boom")):
            sc, pas, ev, spans, llm_used = _score_with_llm_if_needed(
                criterion,
                segment_objects,
                role_map={"SPEAKER_1": "agent"},
                analyzer=_StubAnalyzer(),
                profile_name="callcenter",
            )

        # Redaction failed -> must NOT call LLM (PII safety), fall back to rules.
        assert llm_used is False
        assert _StubAnalyzer.client.received_user == ""  # type: ignore[attr-defined]
        # Rule-based fallback still produces a valid score.
        assert 0.0 <= sc <= 1.0
