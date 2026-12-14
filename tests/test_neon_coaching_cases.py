"""Parametrized coaching specification tests and PR 01 regressions."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from scripts.neon_coaching_baseline import build_baseline_report, write_baseline_report
from src.agent_performance import compute_call_agent_performance
from src.api import app
from src.api.dependencies import get_cache
from src.caching import AggregateCache, precompute_agent_aggregates
from src.compliance_qa import score_call_with_default_scorecard
from src.core.models import CallAnalysisReport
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
    assert report["counts"]["pass"] >= 1

    k09_entry = next(c for c in report["cases"] if c["id"] == "K09")
    assert k09_entry["status"] == "pass"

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
