"""Parametrized coaching specification tests and PR 01 regressions."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from scripts.neon_coaching_baseline import build_baseline_report, write_baseline_report
from src.agent_performance import (
    compute_call_agent_performance,
    compute_talk_ratios,
    count_questions_in_text,
)
from src.alerting import run_alerts_on_results
from src.analysis.active_listening import ActiveListeningBehaviorAnalyzer
from src.api import app
from src.api.dependencies import get_cache
from src.caching import AggregateCache, precompute_agent_aggregates
from src.compliance_qa import score_call_with_default_scorecard
from src.core.models import AnalysisContext, CallAnalysisReport, Segment, Transcript
from src.core.word_turns import build_verified_turn_view
from src.diarization_shadow import run_local_deterministic_eval
from tests.coaching_cases_loader import (
    all_cases,
    get_case_by_id,
    grouped_cases,
    turns_to_segments,
)

_GROUPS = grouped_cases()
_DIALOGUE_CASES = _GROUPS["dialogue"]
_LLM_STUB_CASES = _GROUPS["llm_stub"]


def _make_perf_report_obj(empathy: float, segs: list[dict[str, Any]]) -> CallAnalysisReport:
    return CallAnalysisReport(
        segments=segs,
        sentiment_results=[{"label": "neutral", "score": 0.9} for _ in segs],
        results={
            "agent_performance": {
                "agent": {
                    "talk_ratio": 0.5,
                    "talk_listen_ratio": 1.0,
                    "question_density": 0.0,
                    "lexical_formality": 0.5,
                    "sentiment_variance": 0.0,
                    "empathy_score": float(empathy),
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
        },
    )


def test_coaching_cases_schema_and_partition() -> None:
    cases = all_cases()
    assert len(cases) == 22
    ids = [c["id"] for c in cases]
    assert ids == [f"K{i:02d}" for i in range(1, 23)]

    partitioned_ids = [c["id"] for group in _GROUPS.values() for c in group]
    assert sorted(partitioned_ids) == sorted(ids)


@pytest.mark.parametrize("case", _DIALOGUE_CASES, ids=lambda c: c["id"])
def test_dialogue_cases_baseline_loader(case: dict[str, Any]) -> None:
    segments, role_map = turns_to_segments(case["input"])
    assert len(segments) == len(case["input"]["turns"])
    assert all(seg["properties"]["turn_id"] == f"t{i + 1}" for i, seg in enumerate(segments))

    if "times" in case["input"]:
        assert all("start" in seg and "end" in seg for seg in segments)
    else:
        assert all("start" not in seg and "end" not in seg for seg in segments)

    if "words" in case["input"]:
        assert "words" in segments[0]
        assert len(segments[0]["words"]) == len(case["input"]["words"])

    perf = compute_call_agent_performance(segments, role_map=role_map)
    qa = score_call_with_default_scorecard(segments, role_map=role_map, use_llm=False)
    assert perf is not None
    assert "status" in qa


@pytest.mark.parametrize("case", _LLM_STUB_CASES, ids=lambda c: c["id"])
def test_llm_stub_cases_loader(case: dict[str, Any]) -> None:
    segments, role_map = turns_to_segments(case["input"])
    assert len(segments) == len(case["input"]["turns"])
    assert role_map == {"agent": "agent", "customer": "customer"}


def test_k09_cache_direct_and_http(tmp_path) -> None:
    """AUD-20 / K09 regression: equal-length distinct calls must not collide; 0.0 preserved."""
    k09 = get_case_by_id("K09")
    inp = k09["input"]
    expect = k09["expect"]

    # 1) Direct precompute_agent_aggregates with single AggregateCache instance
    direct_cache = AggregateCache(cache_dir=str(tmp_path / "direct_agg"))
    empathies_direct: list[float] = []
    hits_direct: list[bool] = []
    for call_id, empathy in inp["requests"]:
        segs = [{"speaker": "agent", "text": f"Samtal {call_id}", "start": 0.0, "end": 1.0}]
        report = _make_perf_report_obj(float(empathy), segs)
        report_dict = {**report.to_dict(), "call_id": call_id}
        res = precompute_agent_aggregates(
            [report_dict],
            cache=direct_cache,
            agent_id=inp["agent_id"],
            window=inp["window"],
        )
        empathies_direct.append(res["averages"]["empathy_score"])
        hits_direct.append(bool(res["cache_hit"]))

    assert empathies_direct == [float(v) for v in expect["empathy"]]
    assert hits_direct == list(expect["cache_hit"])

    # 2) HTTP POST /agent_performance/{agent_id} with shared AggregateCache instance
    http_cache = AggregateCache(cache_dir=str(tmp_path / "http_agg"))
    calls_by_id = {
        "c1": [{"speaker": "agent", "text": "Kort info", "start": 0.0, "end": 1.0}],
        "c2": [{"speaker": "agent", "text": "Full empati", "start": 0.0, "end": 1.0}],
    }
    empathy_by_id = {"c1": 0.0, "c2": 1.0}

    def _fake_analyze(
        segs: list[dict[str, Any]], *_args: Any, **_kwargs: Any
    ) -> CallAnalysisReport:
        cid = "c1" if segs == calls_by_id["c1"] else "c2"
        return _make_perf_report_obj(empathy_by_id[cid], segs)

    from src.pipeline import CallAnalysisPipeline

    client = TestClient(app)
    app.dependency_overrides[get_cache] = lambda: http_cache
    try:
        with patch.object(CallAnalysisPipeline, "analyze_segments", side_effect=_fake_analyze):
            empathies_http: list[float] = []
            hits_http: list[bool] = []
            for call_id, _expected_emp in inp["requests"]:
                resp = client.post(
                    f"/agent_performance/{inp['agent_id']}",
                    json={
                        "agent_id": inp["agent_id"],
                        "window": inp["window"],
                        "segments_list": [calls_by_id[call_id]],
                    },
                )
                assert resp.status_code == 200
                body = resp.json()
                empathies_http.append(body["metrics"]["averages"]["empathy_score"])
                hits_http.append(bool(body["cached"]))

            assert empathies_http == [0.0, 1.0, 1.0]
            assert hits_http == [False, False, True]

            # Explicit reanalyze=True must refresh the aggregate cache as well
            refresh_resp = client.post(
                f"/agent_performance/{inp['agent_id']}",
                json={
                    "agent_id": inp["agent_id"],
                    "window": inp["window"],
                    "segments_list": [calls_by_id["c2"]],
                    "reanalyze": True,
                },
            )
            assert refresh_resp.status_code == 200
            assert refresh_resp.json()["cached"] is False
    finally:
        app.dependency_overrides.pop(get_cache, None)


def test_pr02_k04_active_listening_agent_only_and_word_boundaries() -> None:
    k04 = get_case_by_id("K04")
    segments, role_map = turns_to_segments(k04["input"])
    ctx = AnalysisContext(
        segments=[Segment.from_dict(s) for s in segments],
        results={"role": {"roles": role_map}},
    )
    out = ActiveListeningBehaviorAnalyzer().analyze(ctx)
    assert out["backchannel_count"] == 0
    assert out["listening_score"] is None
    assert out["tips"] == []
    assert out["status"] == "not_evaluable"

    # Even if spoken by an agent, "Jag" must never match substring "ja"
    agent_ctx = AnalysisContext(
        segments=[Segment(0.0, 2.0, "Jag vet inte.", speaker="agent")],
        results={"role": {"roles": role_map}},
    )
    agent_out = ActiveListeningBehaviorAnalyzer().analyze(agent_ctx)
    assert agent_out["backchannel_count"] == 0


def test_pr02_k05_k06_overlap_pause_confirming_and_cut_in() -> None:
    k05 = get_case_by_id("K05")
    segs5, rmap5 = turns_to_segments(k05["input"])
    perf5 = compute_call_agent_performance(segs5, role_map=rmap5)
    assert perf5.agent.overlap_seconds == 0.0
    assert perf5.agent.positive_pause_count == 1
    assert perf5.agent.intervention_count == 0
    assert perf5.agent.overlap_review_needed is False

    k06 = get_case_by_id("K06")
    segs6, rmap6 = turns_to_segments(k06["input"])
    perf6 = compute_call_agent_performance(segs6, role_map=rmap6)
    assert perf6.agent.overlap_seconds == 5.0
    assert perf6.agent.overlap_review_needed is True
    assert perf6.agent.intervention_count == 0
    assert all("overlap" not in f and "interrupt" not in f for f in perf6.agent.compliance_flags)

    listening6 = ActiveListeningBehaviorAnalyzer().analyze(
        AnalysisContext(
            segments=[Segment.from_dict(s) for s in segs6],
            results={"role": {"roles": rmap6}},
        )
    )
    assert listening6["overlap_seconds"] == 5.0
    assert listening6["review_overlap"] is True
    assert listening6["automatic_penalty"] is False

    # Short confirming "Mm" overlap must not be flagged as disruptive or review-needed
    mm_segs = [
        {
            "speaker": "customer",
            "text": "Jag har fått problem med fakturan.",
            "start": 0.0,
            "end": 6.0,
        },
        {"speaker": "agent", "text": "Mm", "start": 2.0, "end": 2.4},
    ]
    mm_perf = compute_call_agent_performance(mm_segs, role_map=rmap5)
    assert mm_perf.agent.intervention_count == 0
    assert mm_perf.agent.overlap_review_needed is False


def test_pr02_k07_question_counting_variants() -> None:
    k07 = get_case_by_id("K07")
    segs7, rmap7 = turns_to_segments(k07["input"])
    perf7 = compute_call_agent_performance(segs7, role_map=rmap7)
    assert perf7.agent.question_count == 1
    assert perf7.agent.metrics_v2["question_count"].value == 1

    assert count_questions_in_text("Har du kundnummer? Och när fick du fakturan?") == 2
    assert count_questions_in_text("Vad heter du och hur kan jag hjälpa dig") == 2
    assert count_questions_in_text("Hur kan du se det") == 1
    assert count_questions_in_text("Kan du kontrollera det") == 1
    assert count_questions_in_text("Jag vet inte vad som hände.") == 0
    assert count_questions_in_text("Vad bra!") == 0


def test_pr02_k08_unknown_agent_no_fabricated_fallbacks_or_alerts() -> None:
    k08 = get_case_by_id("K08")
    segs8, rmap8 = turns_to_segments(k08["input"])
    perf8 = compute_call_agent_performance(
        segs8,
        role_map=rmap8,
        sentiment_results=[{"label": "negativ", "score": 0.9}],
    )
    assert perf8.agent.status == "not_evaluable"
    assert perf8.agent.status_reason == "no_identified_agent"
    assert perf8.agent.talk_ratio is None
    assert perf8.agent.talk_listen_ratio is None
    assert perf8.agent.empathy_score is None
    assert perf8.agent.de_escalation_effectiveness is None
    assert perf8.agent.compliance_flags == []
    assert perf8.local_coaching_hints == []
    assert perf8.agent.metrics_v2["empathy"].status == "not_evaluable"

    alerts = run_alerts_on_results(
        {
            "role": {"roles": {}, "num_agent_turns": 0, "num_customer_turns": 0},
            "agent_performance": perf8.model_dump(),
            "llm": {"trajectory": {"customer_sentiment_slope": -0.8, "escalation_events": []}},
        }
    )
    assert alerts == []


def test_pr02_k15_mixed_segment_words_and_sentiment_isolation() -> None:
    k15 = get_case_by_id("K15")
    segs15, rmap15 = turns_to_segments(k15["input"])
    sentiments = [{"label": "negativ", "score": 0.9}]

    view = build_verified_turn_view(segs15, role_map=rmap15, sentiment_results=sentiments)
    assert view["mixed_segment_indices"] == [0]
    assert all(t["sentiment"] is None for t in view["turns"])
    assert all(t["sentiment_status"] == "excluded_mixed_segment" for t in view["turns"])

    perf15 = compute_call_agent_performance(segs15, role_map=rmap15, sentiment_results=sentiments)
    assert perf15.agent.empathy_score is None
    assert perf15.agent.metrics_v2["empathy"].status == "not_evaluable"

    qa15 = score_call_with_default_scorecard(segs15, role_map=rmap15, use_llm=False)
    emp_crit = next(c for c in qa15["criteria_results"] if c["id"] == "empathy")
    assert emp_crit["passed"] is not True
    for span in emp_crit.get("evidence_spans") or []:
        if span.get("speaker_role") == "agent":
            assert "beklagar" not in span["text"].lower()


def test_pr02_same_role_union_unknown_ratio_and_neutral_vs_failed_sentiment() -> None:
    overlapping_agent_and_unknown = [
        {"speaker": "agent", "text": "Första delen", "start": 0.0, "end": 4.0},
        {"speaker": "agent", "text": "Andra delen", "start": 2.0, "end": 5.0},
        {"speaker": "UNKNOWN", "text": "Okänd", "start": 5.0, "end": 10.0},
    ]
    ratios = compute_talk_ratios(
        overlapping_agent_and_unknown,
        role_map={"agent": "agent"},
    )
    assert ratios["agent_talk_time_s"] == 5.0
    assert ratios["total_talk_time_s"] == 10.0
    assert ratios["unknown_role_time_ratio"] == 0.5

    # K02: verified neutral sentiment -> empathy is not_applicable (not 0.4 or not_evaluable)
    k02 = get_case_by_id("K02")
    segs2, rmap2 = turns_to_segments(k02["input"])
    perf_neutral = compute_call_agent_performance(
        segs2,
        role_map=rmap2,
        sentiment_results=[{"label": "neutral", "score": 0.9}] * len(segs2),
    )
    assert perf_neutral.agent.metrics_v2["empathy"].status == "not_applicable"
    assert perf_neutral.agent.metrics_v2["empathy"].opportunities == 0
    assert perf_neutral.agent.empathy_score is None

    # Failed sentiment model -> not_evaluable
    perf_failed = compute_call_agent_performance(
        segs2,
        role_map=rmap2,
        sentiment_results=[{"label": "neutral", "score": 0.0, "fallback": True}] * len(segs2),
    )
    assert perf_failed.agent.metrics_v2["empathy"].status == "not_evaluable"
    assert perf_failed.agent.metrics_v2["empathy"].opportunities is None


def test_pr02_shadow_mode_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubPipe:
        def analyze(self, texts, **kwargs):
            return [{"label": "negativ", "score": 0.85} for _ in texts]

    monkeypatch.setattr(
        "src.analysis.sentiment.SentimentAnalyzer._get_pipeline",
        lambda self: _StubPipe(),
    )
    monkeypatch.setattr(
        "src.analysis.sentiment.SentimentPipeline.analyze",
        lambda self, texts, **kwargs: [{"label": "negativ", "score": 0.85} for _ in texts],
    )
    monkeypatch.setattr(
        "transformers.pipeline", lambda *a, **k: (_ for _ in ()).throw(OSError("off"))
    )

    k08 = get_case_by_id("K08")
    segs8, _ = turns_to_segments(k08["input"])
    tx8 = Transcript(
        model="stub",
        backend="stub",
        language="sv",
        duration=None,
        processing_time=0.1,
        segments=[Segment.from_dict(s) for s in segs8],
    )
    _, shadow8 = run_local_deterministic_eval(
        diared_transcript=tx8,
        profile="callcenter",
        qa_scorecard="standard_support_v1",
        device="cpu",
    )
    assert shadow8["agent_performance"]["agent"]["status"] == "not_evaluable"
    assert shadow8["agent_performance"]["agent"]["empathy_score"] is None
    assert shadow8["role"]["lexical_formality"] is None
    assert shadow8["qa"]["status"] == "not_evaluable"

    # 4-segment call (>= 4 threshold) runs active_listening in shadow mode too
    tx4 = Transcript(
        model="stub",
        backend="stub",
        language="sv",
        duration=8.0,
        processing_time=0.1,
        segments=[
            Segment(0.0, 2.0, "Jag vet inte.", speaker="UNKNOWN"),
            Segment(2.0, 4.0, "Hej.", speaker="UNKNOWN"),
            Segment(4.0, 6.0, "Ja kanske.", speaker="UNKNOWN"),
            Segment(6.0, 8.0, "Tack.", speaker="UNKNOWN"),
        ],
    )
    _, shadow4 = run_local_deterministic_eval(
        diared_transcript=tx4,
        profile="callcenter",
        qa_scorecard="standard_support_v1",
        device="cpu",
    )
    assert shadow4["active_listening"]["status"] == "not_evaluable"
    assert shadow4["active_listening"]["listening_score"] is None
    assert shadow4["active_listening"]["tips"] == []

    k15 = get_case_by_id("K15")
    segs15, _ = turns_to_segments(k15["input"])
    tx15 = Transcript(
        model="stub",
        backend="stub",
        language="sv",
        duration=5.0,
        processing_time=0.1,
        segments=[Segment.from_dict(s) for s in segs15],
    )
    _, shadow15 = run_local_deterministic_eval(
        diared_transcript=tx15,
        profile="callcenter",
        qa_scorecard="standard_support_v1",
        device="cpu",
    )
    assert shadow15["agent_performance"]["agent"]["empathy_score"] is None
    emp_crit = next(c for c in shadow15["qa"]["criteria_results"] if c["id"] == "empathy")
    assert emp_crit["passed"] is not True


def test_timeseries_and_assignment_cases_loader() -> None:
    k10 = get_case_by_id("K10")
    assert len(k10["input"]["calls"]) == 4
    assert k10["input"]["orders"] == [[0, 1, 2, 3], [3, 2, 1, 0]]
    assert k10["expect"]["filtered_ids"] == ["c2", "c3"]

    k18 = get_case_by_id("K18")
    assert len(k18["input"]["assignments"]) == 4
    assert k18["expect"]["included"] == ["c1"]


def test_baseline_report_is_privacy_safe(tmp_path) -> None:
    report = build_baseline_report()
    assert report["counts"]["total"] == 22
    assert report["counts"]["pass"] >= 7

    by_id = {c["id"]: c for c in report["cases"]}
    for cid in ("K04", "K05", "K06", "K07", "K08", "K09", "K15"):
        assert by_id[cid]["status"] == "pass", f"Expected {cid} to pass: {by_id[cid]}"

    out_path = write_baseline_report(output_path=tmp_path / "baseline.json")
    serialized = out_path.read_text(encoding="utf-8")
    parsed = json.loads(serialized)
    assert parsed["privacy"] == "no_raw_transcript_text"

    # Zero raw transcript text fragments from NEON_COACHING_CASES.json may appear
    for case in all_cases():
        for turn in case.get("input", {}).get("turns", []):
            utterance = turn[2:].strip()
            if len(utterance) >= 6:
                assert utterance not in serialized
