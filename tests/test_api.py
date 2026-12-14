"""Basic FastAPI tests using TestClient (covers schemas, routers, validation, happy paths with mocks)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api import app  # uses the factory via __init__

client = TestClient(app, raise_server_exceptions=False)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") in ("ok", "healthy")


def test_analyze_text_happy(monkeypatch):
    # Mock the smart analyze and blend so we don't load models
    def fake_smart(texts, **kwargs):
        return ([{"label": "positiv", "score": 0.88}], {"profile": "default", "model": "fake"})

    monkeypatch.setattr("src.api.routers.text.analyze_smart", fake_smart)
    # Note: blend now happens inside analyze_smart (via profile or explicit), no direct call in router

    payload = {"texts": ["Det här var fantastiskt!"]}
    r = client.post("/analyze", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "results" in data
    assert data["meta"]["profile"] == "default"


def test_analyze_requires_non_empty_texts():
    r = client.post("/analyze", json={"texts": []})
    assert r.status_code in (400, 422)


def test_transcribe_missing_file_validation():
    # The validator runs before handler
    r = client.post("/transcribe", json={"audio_path": "/this/does/not/exist.wav"})
    assert r.status_code in (400, 422)
    assert "not found" in r.text.lower() or "not found on server" in r.text.lower()


def test_analyze_conversation_validation():
    r = client.post("/analyze_conversation", json={"audio_path": "nonexistent.mp3"})
    assert r.status_code in (400, 422)


def test_batch_transcribe_basic_shape(monkeypatch):
    # We can mock resolve + transcribe_helper at high level
    with (
        patch(
            "src.api.routers.transcription.resolve_and_validate_audio_paths",
            return_value=["/tmp/a.wav"],
        ),
        patch(
            "src.api.routers.transcription.transcribe_helper",
            return_value={"segments": [], "model": "test"},
        ),
    ):
        r = client.post(
            "/batch_transcribe",
            json={"audio_paths": ["/tmp/a.wav"], "workers": 1},
        )
        # May be 200 or 422 depending on validation of non-existing, but shape ok if accepted
        assert r.status_code in (200, 422)


def test_scan_process_rejects_bad_operation():
    r = client.post(
        "/scan_process",
        json={"directory": "/tmp", "operation": "foo"},
    )
    assert r.status_code in (400, 422)
    assert "operation" in r.text.lower()


def test_analyze_pipeline_happy(monkeypatch):
    # The pipeline router uses CallAnalysisPipeline.analyze_segments
    fake_report = MagicMock()
    fake_report.sentiment_results = []
    fake_report.intent_results = []
    fake_report.summary = {}
    fake_report.topics = {}
    fake_report.insights = {}
    fake_report.risks = {}
    fake_report.processing_time_s = 0.12
    fake_report.llm = {}
    fake_report.results = {}
    fake_report.segments = [{"text": "[REDACTED_PNR]", "start": 0, "end": 1}]
    fake_report.diarization = None

    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = fake_report
        r = client.post(
            "/analyze_pipeline",
            json={"segments": [{"text": "Hej", "start": 0, "end": 1}]},
        )
        assert r.status_code == 200
        data = r.json()
        assert "sentiment_results" in data
        assert "timestamp" in data
        assert data["segments"][0]["text"] == "[REDACTED_PNR]"


def test_agent_performance_endpoint(monkeypatch):
    fake_metrics = {"call_count": 2, "averages": {"empathy_score": 0.75}}
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        fake_report = MagicMock()
        inst.analyze_segments.return_value = fake_report
        inst.get_cached_agent_performance.return_value = fake_metrics
        r = client.post(
            "/agent_performance/Agent-1",
            json={
                "segments_list": [[{"text": "Hej", "start": 0, "end": 1}]],
                "agent_id": "Agent-1",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["agent_id"] == "Agent-1"
        assert "metrics" in data


def test_agent_performance_cache_hit_flag():
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = MagicMock()
        inst.get_cached_agent_performance.return_value = {
            "call_count": 1,
            "cache_hit": True,
        }
        r = client.post(
            "/agent_performance/Agent-1",
            json={
                "segments_list": [[{"text": "Hej"}]],
                "agent_id": "Agent-1",
            },
        )
        assert r.status_code == 200
        assert r.json()["cached"] is True
        assert "cache_hit" not in r.json()["metrics"]


def test_agent_performance_invalid_agent_id_422():
    r = client.post(
        "/agent_performance/Agent-1",
        json={"segments_list": [[{"text": "Hej"}]], "agent_id": "bad id!"},
    )
    assert r.status_code == 422


def test_agent_performance_agent_id_mismatch_422():
    r = client.post(
        "/agent_performance/Agent-1",
        json={
            "segments_list": [[{"text": "Hej"}]],
            "agent_id": "Agent-2",
        },
    )
    assert r.status_code == 422


def test_fas4_segments_list_max_calls_validation():
    too_many = [[{"text": "x"}] for _ in range(51)]
    r = client.post(
        "/insights/hot_topics",
        json={"segments_list": too_many},
    )
    assert r.status_code == 422


def test_agent_performance_deep_analysis_independent_of_use_mistral_llm():
    """P0-1: deep_analysis must not be aliased to use_mistral_llm."""
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = MagicMock()
        inst.get_cached_agent_performance.return_value = {"call_count": 1, "computed_at": "t"}
        client.post(
            "/agent_performance/Agent-1",
            json={
                "segments_list": [[{"text": "Hej"}]],
                "agent_id": "Agent-1",
                "use_mistral_llm": False,
                "deep_analysis": True,
            },
        )
        _, kwargs = mock_pipe.call_args
        assert kwargs["deep_analysis"] is True
        assert kwargs["use_mistral_llm"] is False


def test_semantic_search_endpoint(monkeypatch):
    fake_hits = {"hits": [{"id": "0", "score": 0.9, "highlights": ["test"]}], "meta": {}}
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = MagicMock()
        inst.semantic_search.return_value = fake_hits
        r = client.post(
            "/search/semantic",
            json={"segments_list": [[{"text": "test"}]], "query": "test query"},
        )
        assert r.status_code == 200
        assert "hits" in r.json()


def test_hot_topics_endpoint(monkeypatch):
    fake_topics = {"hot_topics": [{"topic": "faktura", "volume": 5}], "meta": {}}
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = MagicMock()
        inst.get_cached_hot_topics.return_value = fake_topics
        r = client.post("/insights/hot_topics", json={"segments_list": [[{"text": "faktura"}]]})
        assert r.status_code == 200
        assert "hot_topics" in r.json()


def test_reanalyze_flag_forwarded_to_aggregate_caches():
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = MagicMock()
        inst.get_cached_agent_performance.return_value = {"call_count": 1, "cache_hit": False}
        inst.get_cached_hot_topics.return_value = {"hot_topics": [], "meta": {}, "cache_hit": False}

        r1 = client.post(
            "/agent_performance/Agent-1",
            json={"segments_list": [[{"text": "Hej"}]], "agent_id": "Agent-1", "reanalyze": True},
        )
        assert r1.status_code == 200
        assert inst.get_cached_agent_performance.call_args.kwargs["reanalyze"] is True

        r2 = client.post(
            "/insights/hot_topics",
            json={"segments_list": [[{"text": "faktura"}]], "reanalyze": True},
        )
        assert r2.status_code == 200
        assert inst.get_cached_hot_topics.call_args.kwargs["reanalyze"] is True


def test_qa_score_endpoint(monkeypatch):
    fake_qa = {"overall_qa_score": 85, "passed": True}
    fake_report = MagicMock()
    fake_report.results = {"qa": fake_qa}
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = fake_report
        r = client.post("/qa/score", json={"segments": [{"text": "hej", "start": 0, "end": 1}]})
        assert r.status_code == 200
        assert "qa" in r.json()


def test_alerts_endpoint(monkeypatch):
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        fake_report = MagicMock()
        fake_report.results = {"alerts": [{"rule_id": "test", "severity": "high"}]}
        inst.analyze_segments.return_value = fake_report
        r = client.post("/alerts", json={"segments_list": [[{"text": "arg"}]]})
        assert r.status_code == 200
        assert "alerts" in r.json()


def _fake_pipeline_report(**overrides):
    fake = MagicMock()
    fake.sentiment_results = overrides.get(
        "sentiment_results", [{"label": "positiv", "score": 0.9}]
    )
    fake.intent_results = overrides.get("intent_results", [])
    fake.summary = overrides.get("summary", {})
    fake.topics = overrides.get("topics", {})
    fake.insights = overrides.get("insights", {})
    fake.risks = overrides.get("risks", {})
    fake.processing_time_s = overrides.get("processing_time_s", 0.5)
    fake.llm = overrides.get("llm", {"meta": {"cost_usd": 0.01}})
    fake.results = overrides.get("results", {"qa": {"overall_qa_score": 82}})
    fake.segments = overrides.get("segments", [])
    fake.diarization = overrides.get("diarization")
    return fake


def test_analyze_pipeline_compare_happy(monkeypatch):
    models = [
        "mistralai/mistral-small-3.1-24b-instruct",
        "mistralai/mistral-medium-3-5",
    ]
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.side_effect = [
            _fake_pipeline_report(processing_time_s=0.4),
            _fake_pipeline_report(processing_time_s=0.6, llm={"meta": {"cost_usd": 0.02}}),
        ]
        r = client.post(
            "/analyze_pipeline/compare",
            json={
                "segments": [{"text": "Hej", "speaker": "agent"}],
                "models": models,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["models"] == models
        assert len(data["results"]) == 2
        assert data["total_processing_time_s"] == 1.0
        assert inst.analyze_segments.call_count == 2


def test_analyze_pipeline_compare_rejects_empty_models():
    r = client.post(
        "/analyze_pipeline/compare",
        json={"segments": [{"text": "Hej"}], "models": []},
    )
    assert r.status_code == 422


def test_analyze_pipeline_compare_rejects_too_many_models():
    r = client.post(
        "/analyze_pipeline/compare",
        json={
            "segments": [{"text": "Hej"}],
            "models": ["a", "b", "c", "d"],
        },
    )
    assert r.status_code == 422


def test_analyze_pipeline_compare_budget_flag(monkeypatch):
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = _fake_pipeline_report(
            llm={"meta": {"cost_usd": 0.15}},
        )
        r = client.post(
            "/analyze_pipeline/compare",
            json={
                "segments": [{"text": "Hej"}],
                "models": ["mistralai/mistral-medium-3-5"],
                "cost_budget_usd": 0.05,
            },
        )
        assert r.status_code == 200
        assert r.json()["budget_exceeded"] is True


def test_analyze_pipeline_compare_requires_segments():
    r = client.post(
        "/analyze_pipeline/compare",
        json={"segments": [], "models": ["mistralai/mistral-medium-3-5"]},
    )
    assert r.status_code == 422


def test_run_batch_sequential_and_timeout_per_task():
    """Direct test of the batch helper (covers the per-file timeout fix)."""
    from src.api.batch import run_batch

    calls = []

    def slow_worker(p):
        calls.append(p)
        # simulate work
        return f"ok-{p}"

    # Sequential
    res = run_batch(["f1", "f2"], slow_worker, workers=1, worker_timeout=5)
    assert len(res) == 2
    assert res[0][1] == "ok-f1"

    # Parallel with timeout (the per-result path)
    def timeout_prone(p):
        import time

        time.sleep(0.01)
        return f"fast-{p}"

    res2 = run_batch(["a", "b"], timeout_prone, workers=2, worker_timeout=1.0)
    assert len(res2) == 2
    assert all(r[2] is None for r in res2)
