"""Dedicated unit tests for under-tested registry analyzers (core coverage)."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.analysis.aspect import AspectAnalyzer
from src.analysis.empathy_scoring import EmpathyScoringAnalyzer
from src.analysis.resolution_probability import ResolutionProbabilityPredictor
from src.core.models import AnalysisContext, Segment


def _seg(text: str, start: float = 0.0, end: float = 1.0, speaker: str = "agent") -> Segment:
    return Segment(text=text, start=start, end=end, speaker=speaker)


def test_aspect_empty_segments() -> None:
    assert AspectAnalyzer().analyze(AnalysisContext(segments=[])) == []


def test_aspect_detects_billing_keyword() -> None:
    analyzer = AspectAnalyzer()
    analyzer._sentiment = MagicMock()
    analyzer._sentiment.analyze.return_value = [{"label": "negativ", "score": 0.9}]
    ctx = AnalysisContext(
        segments=[_seg("Min faktura är fel och jag vill ha återbetalning")],
        results={"sentiment": [{"label": "negativ", "score": 0.9}]},
    )
    out = analyzer.analyze(ctx)
    assert out
    assert any(item.get("aspect") == "fakturering_pris" for item in out)


def test_empathy_empty_and_positive_language() -> None:
    empty = EmpathyScoringAnalyzer().analyze(AnalysisContext(segments=[]))
    assert empty["overall_empathy"] == 50

    ctx = AnalysisContext(
        segments=[_seg("Jag förstår, det måste vara frustrerande. Jag ska hjälpa dig.")],
        results={
            "sentiment": [{"label": "positiv", "score": 0.8}],
            "negation": [],
        },
    )
    scored = EmpathyScoringAnalyzer().analyze(ctx)
    assert scored["overall_empathy"] > 50
    assert scored["per_segment"]


def test_resolution_probability_improving_sentiment() -> None:
    ctx = AnalysisContext(
        segments=[
            _seg("Min faktura stämmer inte", speaker="SPEAKER_0"),
            _seg("Jag ska titta på fakturan direkt", speaker="SPEAKER_1"),
            _seg("Tack, nu ser den rätt ut", speaker="SPEAKER_0"),
            _seg("Behöver du något annat?", speaker="SPEAKER_1"),
            _seg("Nej tack, nu stämmer det.", speaker="SPEAKER_0"),
        ],
        results={
            "role": {"roles": {"SPEAKER_0": "customer", "SPEAKER_1": "agent"}},
            "sentiment": [
                {"label": "negativ", "score": 0.9},
                {"label": "neutral", "score": 0.9},
                {"label": "positiv", "score": 0.85},
                {"label": "neutral", "score": 0.9},
                {"label": "positiv", "score": 0.9},
            ],
            "customer_effort": {"overall_ces": 30},
            "empathy": {"overall_empathy": 70},
        },
    )
    out = ResolutionProbabilityPredictor().analyze(ctx)
    assert out["resolution_probability"] is None
    assert out["calibrated"] is False
    assert out["is_verified_fcr"] is False
    assert out["experimental_method_version"] == "experimental_heuristic_v1"
    assert out["experimental_probability"] > 65
    assert out["factors"]["customer_sentiment_trend"] == "improving"
    assert out["customer_observations"] == 3
    assert out["confidence"] == 65
    assert "recommended_action" in out


def test_resolution_probability_empty_and_ignores_agent_positivity() -> None:
    empty = ResolutionProbabilityPredictor().analyze(AnalysisContext(segments=[]))
    assert empty["resolution_probability"] is None
    assert empty["experimental_probability"] is None
    assert empty["calibrated"] is False
    assert empty["is_verified_fcr"] is False
    assert empty["resolution_status"] == "not_evaluable"

    # K13-style: negative customer turn + polite positive agent turn
    ctx = AnalysisContext(
        segments=[
            _seg("Det fungerar fortfarande inte.", speaker="customer"),
            _seg("Perfekt, tack så mycket!", speaker="agent"),
        ],
        results={
            "role": {"roles": {"customer": "customer", "agent": "agent"}},
            "sentiment": [
                {"label": "negativ", "score": 0.9},
                {"label": "positiv", "score": 0.99},
            ],
        },
    )
    out = ResolutionProbabilityPredictor().analyze(ctx)
    assert out["resolution_probability"] is None
    assert out["resolution_status"] == "unresolved"
    assert out["customer_recovery"] is False
    assert out["customer_observations"] == 1
    assert out["factors"]["customer_sentiment_trend"] == "negative"
    assert out["experimental_probability"] <= 25.0
