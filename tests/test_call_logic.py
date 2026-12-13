"""Regression tests for local-only processing and per-call metrics."""

from unittest.mock import patch

import pytest

from src.agent_performance import compute_call_agent_performance
from src.api.degradation import collect_degraded_reasons
from src.api.helpers import apply_llm_ceiling
from src.customers import clamp_execution_policy
from src.pipeline import CallAnalysisPipeline


@pytest.mark.parametrize("provider", ["openrouter", "groq"])
@pytest.mark.parametrize("reason", ["policy", "redaction"])
def test_blocked_call_stays_local(provider: str, reason: str) -> None:
    """Neither the optional judge nor holistic QA may override a block."""
    pipe = CallAnalysisPipeline(profile="callcenter", provider=provider, deep_analysis=True)
    if reason == "policy":
        apply_llm_ceiling(pipe, clamp_execution_policy(None, requested_llm_enabled=False))
    segments = [
        {"speaker": "customer", "text": "Kan du hjälpa mig med fakturan?"} for _ in range(6)
    ]
    with (
        patch("src.analysis.sentiment.SentimentAnalyzer.analyze") as sentiment,
        patch("src.analysis.llm_judge.LLMJudgeAnalyzer._get_client", return_value=None) as judge,
        patch("src.pipeline_steps.run_llm_holistic", return_value={}) as holistic,
        patch("src.pipeline_steps._llm_credentials_available", return_value=False),
        patch("src.llm.pii_redactor.redact_segments") as redact,
    ):
        sentiment.return_value = [{"label": "neutral", "score": 0.4}] * len(segments)
        if reason == "redaction":
            redact.side_effect = RuntimeError("redaction failed")
        else:
            redact.return_value = (segments, None)
        report = pipe.analyze_segments(segments, selected_analyzers=["sentiment", "llm_judge"])
    holistic.assert_not_called()
    judge.assert_not_called()
    assert "llm_judge" not in report.results["analyzer_routing"]["runtime_selected"]
    assert report.results["agent_performance"]["agent"]["num_customer_turns"] == 6
    assert "qa" in report.results


def test_cache_distinguishes_duration_and_full_text() -> None:
    """Matching prefixes must not overwrite talk time or a late question."""
    agent = {"speaker": "agent", "text": "ord " * 25 + "slut", "start": 0, "end": 1}
    first = compute_call_agent_performance([agent])
    longer = compute_call_agent_performance([{**agent, "end": 5}])
    question = compute_call_agent_performance([{**agent, "text": agent["text"] + "?"}])
    assert first.agent.total_talk_time_s == 1
    assert longer.agent.total_talk_time_s == 5
    assert question.agent.question_density > first.agent.question_density


def test_cache_distinguishes_final_sentiment() -> None:
    """Late changes in customer sentiment must affect the reported trend."""
    segments = [{"speaker": "customer", "text": "Min faktura"}] * 12
    scores = [{"label": "negativ", "score": 0.8}] * len(segments)
    first = compute_call_agent_performance(segments, sentiment_results=scores)
    scores[-1] = {"label": "positiv", "score": 0.9}
    last = compute_call_agent_performance(segments, sentiment_results=scores)
    assert last.customer.sentiment_slope > first.customer.sentiment_slope


@pytest.mark.parametrize("model_available", [True, False])
def test_sentiment_failure_is_distinct_from_neutral(model_available: bool) -> None:
    """Only real neutral predictions may pass the local sentiment check."""
    pipe = CallAnalysisPipeline(profile="callcenter", deep_analysis=True)
    segments = [{"speaker": "customer", "text": "Jag har en fråga om min faktura."}] * 6
    with (
        patch("src.analysis.sentiment.SentimentAnalyzer._get_pipeline") as get_model,
        patch("src.analysis.llm_judge.LLMJudgeAnalyzer._get_client", return_value=None) as judge,
        patch("src.pipeline_steps.run_llm_holistic") as holistic,
        patch("src.pipeline_steps._llm_credentials_available", return_value=False),
    ):
        if model_available:
            get_model.return_value.analyze.return_value = [{"label": "neutral", "score": 0.9}] * 6
        else:
            get_model.side_effect = RuntimeError("model missing")
        holistic.return_value = {"meta": {"llm_used": True}}
        report = pipe.analyze_segments(segments, selected_analyzers=["sentiment", "llm_judge"])
    judge.assert_not_called()
    assert report.results["degradation"]["llm_used"] is model_available
    if model_available:
        holistic.assert_called_once()
        assert collect_degraded_reasons(report) == ["qa:not_evaluable"]
    else:
        holistic.assert_not_called()
        assert all(row["fallback"] for row in report.sentiment_results)
        assert "sentiment:unavailable" in collect_degraded_reasons(report)
