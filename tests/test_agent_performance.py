"""Tests for Fas 4.1 agent performance engine."""

from __future__ import annotations

import pytest

from src.agent_performance import (
    aggregate_agent_performance,
    aggregate_team_performance,
    compute_call_agent_performance,
    compute_compliance_flags,
    compute_empathy_and_deescalation,
    compute_talk_ratios,
)

SEGMENTS_GOOD = [
    {"start": 0, "end": 3, "text": "Hej och välkommen till kundtjänst.", "speaker": "SPEAKER_1"},
    {"start": 3, "end": 7, "text": "Jag är arg på fakturan!", "speaker": "SPEAKER_0"},
    {
        "start": 7,
        "end": 12,
        "text": "Jag beklagar verkligen. Jag förstår att det är frustrerande. Jag fixar det.",
        "speaker": "SPEAKER_1",
    },
    {"start": 12, "end": 15, "text": "Tack, det var bra.", "speaker": "SPEAKER_0"},
]

SEGMENTS_BAD = [
    {"start": 0, "end": 5, "text": "Jag är extremt arg!", "speaker": "SPEAKER_0"},
    {"start": 5, "end": 15, "text": "Okej. Okej. Okej. Det är så här.", "speaker": "SPEAKER_1"},
]

ROLE_MAP = {"SPEAKER_0": "customer", "SPEAKER_1": "agent"}


SENTIMENTS_GOOD = [
    {"label": "neutral", "score": 0.9},
    {"label": "negativ", "score": 0.85},
    {"label": "neutral", "score": 0.9},
    {"label": "positiv", "score": 0.9},
]


class TestAgentPerformanceMetrics:
    def test_talk_ratios(self):
        ratios = compute_talk_ratios(SEGMENTS_GOOD, ROLE_MAP)
        assert 0.0 <= ratios["agent_talk_ratio"] <= 1.0
        assert ratios["customer_talk_ratio"] + ratios["agent_talk_ratio"] == pytest.approx(
            1.0, abs=0.01
        )
        assert ratios["unknown_role_time_ratio"] == 0.0

    def test_empathy_good_agent(self):
        scores = compute_empathy_and_deescalation(
            SEGMENTS_GOOD, ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
        )
        assert scores["empathy_status"] == "measured"
        assert scores["empathy_score"] == 1.0
        assert scores["de_escalation_status"] == "measured"
        assert scores["de_escalation_effectiveness"] == 1.0

    def test_empathy_missing_vs_neutral_sentiment_distinguished(self):
        missing = compute_empathy_and_deescalation(SEGMENTS_GOOD, ROLE_MAP, sentiment_results=None)
        assert missing["empathy_status"] == "not_evaluable"
        assert missing["empathy_score"] is None
        assert missing["empathy_opportunities"] is None

        failed = compute_empathy_and_deescalation(
            SEGMENTS_GOOD,
            ROLE_MAP,
            sentiment_results=[{"label": "neutral", "score": 0.0, "fallback": True}] * 4,
        )
        assert failed["empathy_status"] == "not_evaluable"
        assert failed["empathy_score"] is None

        neutral = compute_empathy_and_deescalation(
            SEGMENTS_GOOD,
            ROLE_MAP,
            sentiment_results=[{"label": "neutral", "score": 0.9}] * 4,
        )
        assert neutral["empathy_status"] == "not_applicable"
        assert neutral["empathy_score"] is None
        assert neutral["empathy_opportunities"] == 0

    def test_compliance_flags_bad_agent(self):
        flags = compute_compliance_flags(SEGMENTS_BAD, ROLE_MAP)
        assert isinstance(flags, list)
        assert len(flags) >= 1

    def test_compute_call_agent_performance(self):
        perf = compute_call_agent_performance(
            SEGMENTS_GOOD, role_map=ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
        )
        assert perf.agent.status == "measured"
        assert perf.agent.empathy_score == 1.0
        assert perf.customer.talk_ratio >= 0.0
        assert isinstance(perf.local_coaching_hints, list)
        assert perf.agent.metrics_v2["empathy"].status == "measured"

    def test_cache_returns_same_result(self):
        p1 = compute_call_agent_performance(
            SEGMENTS_GOOD, role_map=ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
        )
        p2 = compute_call_agent_performance(
            SEGMENTS_GOOD, role_map=ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
        )
        assert p1.agent.empathy_score == p2.agent.empathy_score

    def test_aggregate_agent_performance_excludes_none_from_denominator(self):
        measured = compute_call_agent_performance(
            SEGMENTS_GOOD, role_map=ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
        )
        neutral_na = compute_call_agent_performance(
            SEGMENTS_GOOD,
            role_map=ROLE_MAP,
            sentiment_results=[{"label": "neutral", "score": 0.9}] * 4,
        )
        bad_with_neg = compute_call_agent_performance(
            SEGMENTS_BAD,
            role_map=ROLE_MAP,
            sentiment_results=[
                {"label": "negativ", "score": 0.9},
                {"label": "neutral", "score": 0.9},
            ],
        )
        assert bad_with_neg.agent.empathy_score == 0.0
        agg = aggregate_agent_performance([measured, neutral_na, bad_with_neg], agent_id="Agent-1")
        assert agg["agent_id"] == "Agent-1"
        assert agg["call_count"] == 3
        assert agg["observations"]["empathy_score"] == 2
        assert agg["averages"]["empathy_score"] == pytest.approx(0.5)

    def test_aggregate_team_performance(self):
        perfs = [
            compute_call_agent_performance(
                SEGMENTS_GOOD, role_map=ROLE_MAP, sentiment_results=SENTIMENTS_GOOD
            )
        ]
        agg = aggregate_team_performance(perfs)
        assert agg["team_call_count"] == 1
        assert "team_averages" in agg
