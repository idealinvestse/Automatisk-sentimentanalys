"""Tests for Fas 4.5 AggregateCache and precompute helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest  # noqa: F401

from src.caching import (
    AggregateCache,
    precompute_agent_aggregates,
    precompute_and_cache,
    precompute_hot_topics,
)


@pytest.fixture
def cache(tmp_path):
    return AggregateCache(cache_dir=str(tmp_path / "aggregates"))


class TestAggregateCache:
    def test_set_and_get_file_cache(self, cache):
        cache.set("test-key", {"call_count": 5})
        result = cache.get("test-key")
        assert result is not None
        assert result["call_count"] == 5
        assert "computed_at" in result
        assert "ttl" in result

    def test_cache_miss(self, cache):
        assert cache.get("nonexistent") is None

    def test_precompute_and_cache_hit_flag(self, cache):
        calls = {"n": 0}

        def compute():
            calls["n"] += 1
            return {"value": 42}

        r1 = precompute_and_cache(cache, "k1", compute)
        r2 = precompute_and_cache(cache, "k1", compute)
        assert r1["cache_hit"] is False
        assert r2["cache_hit"] is True
        assert r1["value"] == 42
        assert calls["n"] == 1

    def test_invalidate_removes_matching_entries(self, cache):
        cache.set("key-a", {"marker": "agent:Agent-1:7d:2", "call_count": 2})
        cache.set("key-b", {"marker": "agent:Agent-2:7d:2", "call_count": 1})
        cache.invalidate("agent:Agent-1")
        assert cache.get("key-a") is None
        assert cache.get("key-b") is not None

    def test_is_valid_rejects_expired_entry(self, cache):
        from datetime import datetime, timedelta

        from src.caching import AggregateCache

        old = (datetime.now() - timedelta(days=2)).isoformat()
        assert AggregateCache._is_valid(cache, {"computed_at": old, "ttl": 3600}) is False

    def test_get_bad_json_file_returns_none(self, cache, tmp_path):
        key = "bad-json"
        path = cache._file_path(key)
        path.write_text("{not valid", encoding="utf-8")
        assert cache.get(key) is None

    def test_set_redis_fallback_writes_file_on_failure(self, cache):
        mock_redis = MagicMock()
        mock_redis.set.side_effect = RuntimeError("redis down")
        cache.use_redis = True
        cache.redis_client = mock_redis
        cache.set("rk", {"value": 1})
        path = cache._file_path("rk")
        assert path.is_file()
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["value"] == 1

    def test_redis_cache_hit(self, cache):
        import json

        mock_redis = MagicMock()
        payload = {"computed_at": "2099-01-01T00:00:00", "ttl": 999999, "x": 1}
        mock_redis.get.return_value = json.dumps(payload)
        cache.use_redis = True
        cache.redis_client = mock_redis
        result = cache.get("redis-key")
        assert result is not None
        assert result["x"] == 1

    def test_redis_unavailable_falls_back_to_file(self, tmp_path, monkeypatch):
        mock_redis_mod = MagicMock()
        mock_client = MagicMock()
        mock_client.ping.side_effect = ConnectionError("no redis")
        mock_redis_mod.from_url.return_value = mock_client
        monkeypatch.setattr("src.caching.redis", mock_redis_mod)
        monkeypatch.setattr("src.caching.REDIS_AVAILABLE", True)
        cache = AggregateCache(use_redis=True, cache_dir=str(tmp_path / "agg"))
        cache.set("k", {"v": 2})
        assert cache.get("k") is not None
        assert cache.use_redis is False

    def test_invalidate_redis_and_corrupt_file(self, cache):
        mock_redis = MagicMock()
        mock_redis.scan_iter.return_value = ["agent:1"]
        cache.use_redis = True
        cache.redis_client = mock_redis
        bad = cache.cache_dir / "corrupt.json"
        bad.write_text("x", encoding="utf-8")
        cache.invalidate("agent:1")
        mock_redis.delete.assert_called()
        assert not bad.exists()


class TestPrecomputeHelpers:
    def test_precompute_agent_aggregates_without_cache(self):
        from src.agent_performance import compute_call_agent_performance

        segments = [
            {"start": 0, "end": 2, "text": "Hej välkommen.", "speaker": "A"},
            {"start": 2, "end": 5, "text": "Faktura fel.", "speaker": "C"},
        ]
        perf = compute_call_agent_performance(segments, role_map={"A": "agent", "C": "customer"})
        reports = [{"agent_performance": perf.model_dump()}]
        result = precompute_agent_aggregates(reports, agent_id="Agent-1")
        assert result["call_count"] == 1
        assert "averages" in result

    def test_precompute_agent_aggregates_with_cache_hit(self, cache):
        from src.agent_performance import compute_call_agent_performance

        segments = [
            {"start": 0, "end": 2, "text": "Hej välkommen.", "speaker": "A"},
            {"start": 2, "end": 5, "text": "Faktura fel.", "speaker": "C"},
        ]
        perf = compute_call_agent_performance(segments, role_map={"A": "agent", "C": "customer"})
        reports = [{"agent_performance": perf.model_dump()}]
        r1 = precompute_agent_aggregates(reports, cache=cache, agent_id="Agent-1")
        r2 = precompute_agent_aggregates(reports, cache=cache, agent_id="Agent-1")
        assert r1.get("cache_hit") is False
        assert r2.get("cache_hit") is True

    def test_precompute_hot_topics_with_cache(self, cache, monkeypatch):
        monkeypatch.setattr(
            "src.insights_aggregator.InsightsAggregator.aggregate",
            lambda self, reports: MagicMock(model_dump=lambda: {"topics": []}),
        )
        r1 = precompute_hot_topics([], cache=cache)
        r2 = precompute_hot_topics([], cache=cache)
        assert r1.get("cache_hit") is False
        assert r2.get("cache_hit") is True

    def test_precompute_hot_topics_without_cache(self, monkeypatch):
        monkeypatch.setattr(
            "src.insights_aggregator.InsightsAggregator.aggregate",
            lambda self, reports: MagicMock(model_dump=lambda: {"hot_topics": [], "meta": {}}),
        )
        result = precompute_hot_topics([{"segments": [{"text": "faktura"}]}])
        assert "hot_topics" in result

    def test_equal_length_different_agent_reports_do_not_collide(self, cache):
        from src.llm.schemas import AgentMetrics, CallAgentPerformance, CustomerMetrics

        def _make_report(empathy: float) -> dict:
            perf = CallAgentPerformance(
                agent=AgentMetrics(
                    talk_ratio=0.5,
                    talk_listen_ratio=1.0,
                    question_density=0.0,
                    lexical_formality=0.5,
                    sentiment_variance=0.0,
                    empathy_score=empathy,
                    de_escalation_effectiveness=0.0,
                    compliance_flags=[],
                    num_agent_turns=1,
                ),
                customer=CustomerMetrics(talk_ratio=0.5),
            )
            return {"agent_performance": perf.model_dump()}

        r_zero = precompute_agent_aggregates(
            [_make_report(0.0)], cache=cache, agent_id="a1", window="7d"
        )
        r_one = precompute_agent_aggregates(
            [_make_report(1.0)], cache=cache, agent_id="a1", window="7d"
        )
        assert r_zero["cache_hit"] is False
        assert r_one["cache_hit"] is False
        assert r_zero["averages"]["empathy_score"] == 0.0
        assert r_one["averages"]["empathy_score"] == 1.0

    def test_agent_cache_separates_customer_method_config_time_and_reanalyze(self, cache):
        from src.agent_performance import compute_call_agent_performance

        segments = [{"start": 0, "end": 2, "text": "Hej välkommen.", "speaker": "A"}]
        perf = compute_call_agent_performance(segments, role_map={"A": "agent"})
        reports = [{"call_id": "c1", "agent_performance": perf.model_dump()}]

        base = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
        )
        assert base["cache_hit"] is False

        hit = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
        )
        assert hit["cache_hit"] is True

        diff_cust = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-b",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
        )
        diff_method = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m2",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
        )
        diff_cfg = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-2",
            time_range=("2026-03-01", "2026-03-08"),
        )
        diff_time = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-02", "2026-03-09"),
        )
        refreshed = precompute_agent_aggregates(
            reports,
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
            reanalyze=True,
        )
        deleted_subset = precompute_agent_aggregates(
            [],
            cache=cache,
            agent_id="a1",
            customer_id="cust-a",
            method_version="m1",
            config_fingerprint="cfg-1",
            time_range=("2026-03-01", "2026-03-08"),
        )

        assert diff_cust["cache_hit"] is False
        assert diff_method["cache_hit"] is False
        assert diff_cfg["cache_hit"] is False
        assert diff_time["cache_hit"] is False
        assert refreshed["cache_hit"] is False
        assert deleted_subset["cache_hit"] is False

    def test_hot_topics_equal_length_different_reports_miss_and_reanalyze(self, cache, monkeypatch):
        monkeypatch.setattr(
            "src.insights_aggregator.InsightsAggregator.aggregate",
            lambda self, reports: MagicMock(
                model_dump=lambda: {
                    "hot_topics": [{"topic": reports[0]["segments"][0]["text"]}],
                    "meta": {},
                }
            ),
        )
        r1 = precompute_hot_topics([{"segments": [{"text": "faktura"}]}], cache=cache)
        r2 = precompute_hot_topics([{"segments": [{"text": "avbrott"}]}], cache=cache)
        r3 = precompute_hot_topics([{"segments": [{"text": "avbrott"}]}], cache=cache)
        r4 = precompute_hot_topics(
            [{"segments": [{"text": "avbrott"}]}], cache=cache, reanalyze=True
        )
        assert r1["cache_hit"] is False
        assert r2["cache_hit"] is False
        assert r1["hot_topics"] != r2["hot_topics"]
        assert r3["cache_hit"] is True
        assert r4["cache_hit"] is False

    def test_v2_ignores_legacy_v1_key_and_keeps_pii_out_of_keys(self, cache):
        from src.agent_performance import compute_call_agent_performance

        cache.set("agent:a1:7d:1", {"call_count": 999, "averages": {"empathy_score": 0.99}})
        pii_sentinel = "19850101-1234"
        segments = [{"start": 0, "end": 2, "text": f"Personnummer {pii_sentinel}", "speaker": "C"}]
        perf = compute_call_agent_performance(segments, role_map={"C": "customer"})
        reports = [{"segments": segments, "agent_performance": perf.model_dump()}]
        res = precompute_agent_aggregates(reports, cache=cache, agent_id="a1", window="7d")
        assert res["cache_hit"] is False
        assert res["call_count"] == 1

        for path in cache.cache_dir.glob("*.json"):
            content = path.read_text(encoding="utf-8")
            assert pii_sentinel not in content
            assert pii_sentinel not in path.name


class TestAggregateCacheEdgeCases:
    def test_get_returns_none_for_corrupt_file(self, cache):
        path = cache._file_path("bad-key")
        path.write_text("{not-json", encoding="utf-8")
        assert cache.get("bad-key") is None

    def test_make_key_is_deterministic(self, cache):
        k1 = cache._make_key("prefix", "a", "b")
        k2 = cache._make_key("prefix", "a", "b")
        assert k1 == k2
        assert len(k1) == 16

    def test_is_valid_without_timestamps(self, cache):
        assert cache._is_valid({"value": 1}) is True

    def test_is_valid_rejects_bad_timestamp(self, cache):
        assert cache._is_valid({"computed_at": "not-a-date", "ttl": 3600}) is True

    def test_redis_fallback_when_unavailable(self, tmp_path, monkeypatch):
        fake_redis = MagicMock()
        fake_redis.from_url.side_effect = ConnectionError("redis down")
        monkeypatch.setattr("src.caching.REDIS_AVAILABLE", True)
        monkeypatch.setattr("src.caching.redis", fake_redis)
        cache = AggregateCache(use_redis=True, cache_dir=str(tmp_path / "agg"))
        assert cache.use_redis is False
        cache.set("k", {"x": 1})
        assert cache.get("k") is not None

    def test_redis_get_hit(self, tmp_path, monkeypatch):
        import json

        fake_client = MagicMock()
        fake_client.ping.return_value = True
        payload = json.dumps({"value": 99, "computed_at": "2099-01-01T00:00:00", "ttl": 999999})
        fake_client.get.return_value = payload
        fake_redis = MagicMock()
        fake_redis.from_url.return_value = fake_client
        monkeypatch.setattr("src.caching.REDIS_AVAILABLE", True)
        monkeypatch.setattr("src.caching.redis", fake_redis)
        cache = AggregateCache(use_redis=True, cache_dir=str(tmp_path / "agg"))
        result = cache.get("redis-key")
        assert result is not None
        assert result["value"] == 99

    def test_redis_set_failure_falls_back_to_file(self, tmp_path, monkeypatch):
        fake_client = MagicMock()
        fake_client.ping.return_value = True
        fake_client.set.side_effect = RuntimeError("write failed")
        fake_redis = MagicMock()
        fake_redis.from_url.return_value = fake_client
        monkeypatch.setattr("src.caching.REDIS_AVAILABLE", True)
        monkeypatch.setattr("src.caching.redis", fake_redis)
        cache = AggregateCache(use_redis=True, cache_dir=str(tmp_path / "agg"))
        cache.set("fallback-key", {"marker": "test", "n": 1})
        assert cache._file_path("fallback-key").is_file()

    def test_invalidate_redis_and_corrupt_files(self, tmp_path, monkeypatch):
        fake_client = MagicMock()
        fake_client.ping.return_value = True
        fake_client.scan_iter.return_value = ["agent:1"]
        fake_redis = MagicMock()
        fake_redis.from_url.return_value = fake_client
        monkeypatch.setattr("src.caching.REDIS_AVAILABLE", True)
        monkeypatch.setattr("src.caching.redis", fake_redis)
        cache = AggregateCache(use_redis=True, cache_dir=str(tmp_path / "agg"))
        bad = cache.cache_dir / "corrupt.json"
        bad.write_text("x", encoding="utf-8")
        cache.invalidate("agent:")
        fake_client.delete.assert_called()
        assert not bad.exists()


def test_precompute_server_agent_history_hit_miss_pii_free_and_invalidation(tmp_path) -> None:
    from src.agent_performance import compute_call_agent_performance
    from src.caching import precompute_server_agent_history

    cache = AggregateCache(cache_dir=str(tmp_path / "hist_cache"))
    pii_sentinel = "19850101-1234"
    segments = [
        {"start": 0, "end": 2, "text": f"Personnummer {pii_sentinel}", "speaker": "A"},
        {"start": 2, "end": 4, "text": "Faktura problem.", "speaker": "C"},
    ]
    perf = compute_call_agent_performance(segments, role_map={"A": "agent", "C": "customer"})
    records = [
        {
            "id": "call-1",
            "revision": 1,
            "updated_at": "2026-03-01T10:05:00+00:00",
            "status": "completed",
            "customer_id": "cust-1",
            "agent_id": "Agent-1",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "occurred_at": "2026-03-01T10:00:00Z",
            "call_type": "billing",
            "transcript": {"segments": segments},
            "report": {"results": {"agent_performance": perf.model_dump()}},
        }
    ]

    r1 = precompute_server_agent_history(records, agent_id="Agent-1", cache=cache)
    r2 = precompute_server_agent_history(records, agent_id="Agent-1", cache=cache)
    assert r1["cache_hit"] is False
    assert r2["cache_hit"] is True
    assert r2["included_call_ids"] == ["call-1"]

    for cache_file in cache.cache_dir.glob("*.json"):
        raw = cache_file.read_text(encoding="utf-8")
        assert pii_sentinel not in raw
        assert pii_sentinel not in cache_file.name

    cache.invalidate("agent:Agent-1:")
    r3 = precompute_server_agent_history(records, agent_id="Agent-1", cache=cache)
    assert r3["cache_hit"] is False
