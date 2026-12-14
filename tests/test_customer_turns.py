"""Regression tests for speaker assignment and customer-only measurements."""

from typing import Any
from unittest.mock import patch

import pytest

from src.agent_performance import compute_call_agent_performance, compute_empathy_and_deescalation
from src.analysis.role_classifier import RoleAnalyzer
from src.analysis.trajectory import TrajectoryAnalyzer
from src.compliance_qa import QAScorer
from src.core.models import AnalysisContext, Segment, Transcript
from src.diarization import DiarizationPipeline, DiarizationResult, SpeakerSegment
from src.llm.transcript_utils import build_role_labeled_transcript
from src.pipeline import CallAnalysisPipeline


def test_unknown_speakers_are_not_sorted_into_roles() -> None:
    """Without role cues neither speaker contributes to a customer trend."""
    for pair in [("A", "B"), ("B", "A")]:
        ctx = AnalysisContext(segments=[Segment(0, 1, "Hej.", speaker=sp) for sp in pair])
        ctx.results["sentiment"] = [{"label": "positiv", "score": 0.9}] * 2
        ctx.results["role"] = RoleAnalyzer().analyze(ctx)
        assert ctx.results["role"]["roles"] == {"A": "unknown", "B": "unknown"}
        assert TrajectoryAnalyzer().analyze(ctx)["sentiment_trend"] == []


def test_labels_override_phrases_and_include_transfers() -> None:
    """A transfer must not silently drop the third participant."""
    turns = [
        Segment(0, 1, "Välkommen", speaker="Kund"),
        Segment(1, 2, "Min faktura", speaker="Handläggare_1"),
        Segment(2, 3, "Hej", speaker="Kundtjänst"),
    ]
    roles = RoleAnalyzer().analyze(AnalysisContext(segments=turns))["roles"]
    assert roles == {"Kund": "customer", "Handläggare_1": "agent", "Kundtjänst": "agent"}
    assert build_role_labeled_transcript(turns).count("[AGENT]") == 2


def test_agent_qa_does_not_credit_customer_phrases() -> None:
    """Greeting evidence must point at the first agent turn, never the caller."""
    turns = [
        {"speaker": "Kund", "text": "Hej, jag förstår. Tack för samtalet om mitt ärende."},
        {"speaker": "Handläggare", "text": "Välkommen!"},
    ]
    report = QAScorer(scorecard_path="standard_support_v1").score_conversation(turns)
    criteria = {row.id: row for row in report.criteria_results}
    greeting = criteria["greeting"]
    assert greeting.passed
    assert greeting.evidence_spans[0].turn_index == 1
    assert greeting.evidence_spans[0].speaker_role == "agent"
    for key in ("empathy", "closing", "documentation"):
        assert not criteria[key].passed
        assert not criteria[key].evidence_spans


def test_equal_overlap_never_selects_the_first_speaker() -> None:
    """Equal coverage and zero-length speech cannot identify the speaker."""
    turns = [SpeakerSegment(0, 1, "A"), SpeakerSegment(1, 2, "B")]
    for order in (turns, turns[::-1]):
        assigned = DiarizationPipeline().assign_speakers_to_segments(
            [{"start": 0, "end": 2}, {"start": 0, "end": 0}],
            DiarizationResult(segments=order),
        )
        assert all(row["speaker"] == "UNKNOWN" for row in assigned)
        assert all(row["speaker_confidence"] == 0 for row in assigned)


def test_heuristic_audio_reports_role_uncertainty() -> None:
    """Fallback diarization and missing roles must remain visible after enrichment."""
    transcript = Transcript(
        "fake",
        "local",
        "sv",
        2,
        0,
        segments=[Segment(0, 1, "Hej.", speaker="A"), Segment(1, 2, "Hej.", speaker="B")],
        diarization={"backend": "heuristic"},
    )
    pipe = CallAnalysisPipeline(profile="callcenter")
    pipe.llm_blocked = True
    with (
        patch("src.pipeline.AsrRouter.transcribe", return_value=transcript),
        patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_predictions),
    ):
        report = pipe.analyze_audio("synthetic.wav", selected_analyzers=["sentiment", "role"])
    reasons = report.results["degradation"]["reasons"]
    assert {"role:unknown", "diarization:heuristic"} <= set(reasons)
    assert report.results["customer_metrics"]["sentiment_observations"] == 0


def test_neutral_confidence_and_model_failure_do_not_imply_recovery() -> None:
    """Agent positivity and missing predictions cannot improve customer metrics."""
    segments = [
        Segment(i, i + 1, "Svar", speaker=role)
        for i, role in enumerate(["customer", "agent", "customer", "customer"])
    ]
    scores = [
        {"label": "negativ", "score": 0.8},
        {"label": "positiv", "score": 0.99},
        {"label": "neutral", "score": 0.0, "fallback": True},
        {"label": "neutral", "score": 0.95},
    ]
    ctx = AnalysisContext(segments=segments, results={"sentiment": scores})
    assert TrajectoryAnalyzer().analyze(ctx)["sentiment_trend"] == [-0.8, 0.0]
    metrics = compute_call_agent_performance(list(segments), sentiment_results=scores)
    assert metrics.customer.sentiment_observations == 2
    assert metrics.customer.sentiment_slope == pytest.approx(0.8)
    empathy = compute_empathy_and_deescalation(list(segments), sentiment_results=scores)
    assert empathy["de_escalation_effectiveness"] is None
    assert empathy["de_escalation_status"] == "not_evaluable"


def _predictions(ctx: AnalysisContext) -> list[dict[str, Any]]:
    """Produce deterministic offline predictions for a synthetic complaint."""
    return [
        {"label": "negativ" if "problem" in seg.text else "positiv", "score": 0.8}
        for seg in ctx.segments
    ]


def test_reconciliation_matches_full_analysis() -> None:
    """Recompute roles and metrics using all turns, even after multiple updates."""
    pipe = CallAnalysisPipeline(profile="callcenter")
    pipe.llm_blocked = True
    turns = [
        {"speaker": "A", "text": "Jag har ett problem."},
        {"speaker": "B", "text": "Jag kan hjälpa till med det."},
        {"speaker": "A", "text": "Tack, nu fungerar det!"},
    ]
    selected = ["role", "sentiment"]
    with patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_predictions):
        full = pipe.analyze_segments(turns, selected_analyzers=selected)
        first = pipe.analyze_segments_partial(turns[:1], selected_analyzers=selected)
        second = pipe.analyze_segments_partial(
            turns[1:2], previous_results=first.results, selected_analyzers=selected
        )
        second.results["sentiment"] = []
        second.results["llm"] = {"meta": {"llm_used": True}}
        final = pipe.analyze_segments_partial(
            turns[2:], previous_results=second.results, selected_analyzers=selected, reconcile=True
        )
    assert final.segments == full.segments
    assert final.results["partial"]["reconciled"]
    assert final.results["role"]["roles"] == {"A": "customer", "B": "agent"}
    assert "llm" not in final.results
    assert final.results["customer_metrics"]["sentiment_slope"] == pytest.approx(1.6)
    for key in ["agent_performance", "role", "sentiment", "customer_metrics"]:
        assert final.results[key] == full.results[key]


def test_missing_history_skips_final_assessment() -> None:
    """A legacy score list alone cannot represent the conversation."""
    pipe = CallAnalysisPipeline(profile="callcenter")
    with (
        patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_predictions),
        patch.object(pipe, "_run_fas4_enrichment") as enrich,
    ):
        report = pipe.analyze_segments_partial(
            [{"speaker": "Kund", "text": "Hej då."}],
            previous_results={"sentiment": [{"label": "negativ"}]},
            selected_analyzers=["sentiment"],
            reconcile=True,
        )
    enrich.assert_not_called()
    assert report.results["partial"]["incomplete"]
    assert not report.results["partial"]["reconciled"]


def test_partial_history_is_redacted_and_scoped() -> None:
    """Avoid transferring the transcript between different customer configurations."""
    pipe = CallAnalysisPipeline(profile="callcenter", customer_id="demo-a")
    with patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_predictions):
        first = pipe.analyze_segments_partial(
            [{"speaker": "Kund", "text": "Min e-post är test@example.org"}],
            selected_analyzers=["sentiment"],
        )
        assert "test@example.org" not in first.results["partial_segments"][0]["text"]
        assert "text" not in first.results["partial"]
        pipe.customer_id = "demo-b"
        other = pipe.analyze_segments_partial(
            [{"speaker": "Kund", "text": "Hej."}],
            previous_results=first.results,
            selected_analyzers=["sentiment"],
            reconcile=True,
        )
    assert other.results["partial"]["incomplete"]
    assert "partial_segments" not in other.results
    assert len(other.segments) == 1
