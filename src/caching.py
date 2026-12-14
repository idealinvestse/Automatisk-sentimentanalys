"""Pre-computation and advanced caching for Fas 4.5.1.

Extends the simple caches from agent_performance.py, insights_aggregator.py, semantic_search.py and LLM client (Fas 3).

Supports:
- File-based (default, in .cache/aggregates/ as JSON for easy inspection)
- Optional Redis (if 'redis' package installed and REDIS_URL or default)
- In-memory fallback

Pre-computes:
- Agent performance aggregates (daily/weekly per agent or team)
- Hot topics and trends per time window / team (from aggregator)
- Sentiment trends

Smart invalidation strategy (documented and implemented):
- Key includes agent_id, time_bucket (e.g. date or week), data_hash of input reports (so new calls change hash -> auto invalidate for that window).
- Explicit invalidate(key_prefix) for "new call for agent X" or scheduled recompute.
- TTL per entry (e.g. 1 day for daily aggregates).
- On cache hit for "agent performance senaste 7 dagarna" -> instant even for 10k calls.

Usage in pipeline (explicit):
    from .caching import AggregateCache, precompute_agent_aggregates
    cache = AggregateCache(use_redis=False)
    agg = precompute_agent_aggregates(reports, agent_id="Agent-42", cache=cache, window="7d")
    # or pipe.get_cached_agent_performance(...)

Pydantic friendly: caches .model_dump() outputs.

See plan: "Vanliga dashboard-fr├Ñgor (t.ex. "agent performance senaste 7 dagarna") ├ñr snabba ├ñven p├Ñ stora dataset."
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger(__name__)

AGGREGATE_CACHE_VERSION = "v2"
DEFAULT_AGENT_METHOD_VERSION = "agent_agg_v3"
DEFAULT_HOT_TOPICS_METHOD_VERSION = "hot_topics_v1"
_TRANSIENT_REPORT_KEYS = frozenset({"processing_time_s", "computed_at", "_cache_key"})

try:
    import redis  # type: ignore

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None  # type: ignore


def _sha256_canonical(obj: Any) -> str:
    """Return full SHA-256 hex digest of canonical JSON without raw key leakage."""
    canonical = json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _report_as_dict(report: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        return dict(report)
    to_dict = getattr(report, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, dict):
            return dict(data)
    model_dump = getattr(report, "model_dump", None)
    if callable(model_dump):
        data = model_dump()
        if isinstance(data, dict):
            return dict(data)
    return {}


def _extract_report_identity(report: Any) -> dict[str, Any]:
    """Extract non-PII structural identifiers and revisions when present."""
    data = _report_as_dict(report)
    meta_sources: list[dict[str, Any]] = [data]
    if isinstance(data.get("meta"), dict):
        meta_sources.append(data["meta"])
    if isinstance(data.get("results"), dict):
        results_dict = data["results"]
        if isinstance(results_dict.get("meta"), dict):
            meta_sources.append(results_dict["meta"])

    identity_keys = (
        "call_id",
        "id",
        "revision",
        "updated_at",
        "occurred_at",
        "customer_id",
        "agent_id",
        "assignment_status",
        "assignment_source",
        "call_type",
        "agent_intervals",
    )
    identity: dict[str, Any] = {}
    for key in identity_keys:
        val = getattr(report, key, None) if not isinstance(report, dict) else None
        if val is None:
            for src in meta_sources:
                if key in src and src[key] is not None:
                    val = src[key]
                    break
        if val is not None:
            identity[key] = val
    return identity


def _extract_agent_perf_payload(report: Any) -> dict[str, Any] | None:
    candidate: Any = None
    if isinstance(report, dict):
        results = report.get("results")
        if isinstance(results, dict) and "agent_performance" in results:
            candidate = results["agent_performance"]
        elif "agent_performance" in report:
            candidate = report["agent_performance"]
    else:
        results = getattr(report, "results", None)
        if isinstance(results, dict) and "agent_performance" in results:
            candidate = results["agent_performance"]
    model_dump = getattr(candidate, "model_dump", None)
    if callable(model_dump):
        candidate = model_dump()
    if isinstance(candidate, dict) and "agent" in candidate:
        return candidate
    return None


def _report_fingerprint_for_agent(report: Any) -> dict[str, Any]:
    identity = _extract_report_identity(report)
    perf = _extract_agent_perf_payload(report)
    data = _report_as_dict(report)
    sanitized = {k: v for k, v in data.items() if k not in _TRANSIENT_REPORT_KEYS}
    return {
        "identity": identity,
        "perf_hash": _sha256_canonical(perf) if perf is not None else None,
        "content_hash": _sha256_canonical(sanitized) if sanitized else None,
    }


def _report_fingerprint_for_hot_topics(report: Any) -> dict[str, Any]:
    identity = _extract_report_identity(report)
    data = _report_as_dict(report)
    sanitized = {k: v for k, v in data.items() if k not in _TRANSIENT_REPORT_KEYS}
    return {
        "identity": identity,
        "content_hash": _sha256_canonical(sanitized) if sanitized else None,
    }


def _build_agent_aggregate_key(
    reports: list[Any],
    *,
    agent_id: str | None = None,
    window: str = "7d",
    customer_id: str | None = None,
    time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
    method_version: str = DEFAULT_AGENT_METHOD_VERSION,
    config_fingerprint: str | None = None,
) -> str:
    material = {
        "version": AGGREGATE_CACHE_VERSION,
        "kind": "agent",
        "agent_id": agent_id or "team",
        "window": window,
        "time_range": list(time_range) if isinstance(time_range, tuple) else time_range,
        "customer_id": customer_id,
        "method_version": method_version,
        "config_fingerprint": config_fingerprint,
        "report_count": len(reports),
        "reports": [_report_fingerprint_for_agent(r) for r in reports],
    }
    digest = _sha256_canonical(material)[:32]
    return f"agent:{agent_id or 'team'}:{AGGREGATE_CACHE_VERSION}:{digest}"


def _build_hot_topics_key(
    reports: list[Any],
    *,
    window: str = "7d",
    customer_id: str | None = None,
    time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
    method_version: str = DEFAULT_HOT_TOPICS_METHOD_VERSION,
    config_fingerprint: str | None = None,
) -> str:
    material = {
        "version": AGGREGATE_CACHE_VERSION,
        "kind": "hot_topics",
        "window": window,
        "time_range": list(time_range) if isinstance(time_range, tuple) else time_range,
        "customer_id": customer_id,
        "method_version": method_version,
        "config_fingerprint": config_fingerprint,
        "report_count": len(reports),
        "reports": [_report_fingerprint_for_hot_topics(r) for r in reports],
    }
    digest = _sha256_canonical(material)[:32]
    return f"hot_topics:{AGGREGATE_CACHE_VERSION}:{digest}"


class AggregateCache:
    """General cache for pre-computed aggregates (agent metrics, hot topics, trends)."""

    def __init__(
        self,
        use_redis: bool = False,
        redis_url: str | None = None,
        cache_dir: str = ".cache/aggregates",
        default_ttl: int = 3600 * 24,  # 24h
    ):
        self.default_ttl = default_ttl
        self.use_redis = use_redis and REDIS_AVAILABLE
        self.redis_client = None
        if self.use_redis:
            try:
                self.redis_client = redis.from_url(
                    redis_url or "redis://localhost:6379/0", decode_responses=True
                )
                self.redis_client.ping()
                logger.info("AggregateCache using Redis")
            except Exception as e:
                logger.warning("Redis unavailable, falling back to file cache: %s", e)
                self.use_redis = False
                self.redis_client = None

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _make_key(self, prefix: str, *parts: str) -> str:
        base = ":".join([prefix] + [str(p) for p in parts])
        return hashlib.sha256(base.encode()).hexdigest()[:16]  # short safe key

    def _file_path(self, key: str) -> Path:
        safe = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{safe}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        from .core.metrics import record_cache_operation

        if self.redis_client:
            data = self.redis_client.get(key)
            if data:
                try:
                    val = cast(dict[str, Any], json.loads(data))
                    if self._is_valid(val):
                        logger.debug("Aggregate cache HIT (redis): %s", key)
                        record_cache_operation("get", "hit")
                        return {k: v for k, v in val.items() if k != "_cache_key"}
                except Exception:
                    pass
            record_cache_operation("get", "miss")
            return None

        path = self._file_path(key)
        if path.exists():
            try:
                with open(path, encoding="utf-8") as f:
                    val = cast(dict[str, Any], json.load(f))
                if self._is_valid(val):
                    logger.debug("Aggregate cache HIT (file): %s", key)
                    record_cache_operation("get", "hit")
                    return {k: v for k, v in val.items() if k != "_cache_key"}
            except Exception as e:
                logger.warning("Bad aggregate cache file %s: %s", path, e)
        record_cache_operation("get", "miss")
        return None

    def _is_valid(self, val: dict) -> bool:
        if "computed_at" not in val or "ttl" not in val:
            return True
        try:
            computed = datetime.fromisoformat(val["computed_at"])
            ttl = val.get("ttl", self.default_ttl)
            return bool((datetime.now() - computed).total_seconds() < ttl)
        except Exception:
            return True

    def set(self, key: str, value: dict[str, Any], ttl: int | None = None):
        if ttl is None:
            ttl = self.default_ttl
        payload = {
            **value,
            "_cache_key": key,
            "computed_at": datetime.now().isoformat(),
            "ttl": ttl,
        }
        if self.redis_client:
            try:
                self.redis_client.set(key, json.dumps(payload), ex=ttl)
                logger.debug("Aggregate cache SET (redis): %s", key)
                return
            except Exception as e:
                logger.warning("Redis set failed: %s", e)

        path = self._file_path(key)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            logger.debug("Aggregate cache SET (file): %s", key)
            from .core.metrics import record_cache_operation

            record_cache_operation("set", "ok")
        except Exception as e:
            logger.error("Failed to write aggregate cache %s: %s", path, e)

    def invalidate(self, key_prefix: str):
        """Invalidate all keys matching prefix (for new data)."""
        if self.redis_client:
            try:
                # simplistic: delete keys containing prefix (in prod use SCAN + match)
                for k in list(self.redis_client.scan_iter(f"*{key_prefix}*")):
                    self.redis_client.delete(k)
            except Exception:
                pass

        # File based: match stored non-PII _cache_key prefix or explicit test markers
        for p in self.cache_dir.glob("*.json"):
            try:
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                cache_key = str(data.get("_cache_key", ""))
                if key_prefix in cache_key or key_prefix in str(data):
                    p.unlink()
            except Exception:
                p.unlink(missing_ok=True)
        logger.info("Aggregate cache invalidated prefix=%s", key_prefix)


def precompute_and_cache(
    cache: AggregateCache,
    key: str,
    compute_fn: Callable[[], dict[str, Any]],
    ttl: int | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Generic precompute wrapper with cache + invalidation support.

    Adds ``cache_hit`` (bool) so API layers can expose accurate cache semantics.
    """
    if not force_refresh:
        cached = cache.get(key)
        if cached is not None:
            out = dict(cached)
            out["cache_hit"] = True
            return out
    result = compute_fn()
    cache.set(key, result, ttl=ttl)
    stored = cache.get(key) or result
    out = dict(stored)
    out["cache_hit"] = False
    return out


# Concrete precompute helpers (use existing aggregate fns)


def precompute_agent_aggregates(
    reports: list[Any],  # list of CallAnalysisReport or dicts
    cache: AggregateCache | None = None,
    agent_id: str | None = None,
    window: str = "7d",
    *,
    customer_id: str | None = None,
    time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
    method_version: str = DEFAULT_AGENT_METHOD_VERSION,
    config_fingerprint: str | None = None,
    reanalyze: bool = False,
) -> dict[str, Any]:
    """Pre-compute agent or team aggregates with content-addressed caching."""
    from .agent_performance import (
        CallAgentPerformance,
        aggregate_agent_performance,
        aggregate_team_performance,
    )

    key = _build_agent_aggregate_key(
        reports,
        agent_id=agent_id,
        window=window,
        customer_id=customer_id,
        time_range=time_range,
        method_version=method_version,
        config_fingerprint=config_fingerprint,
    )

    def compute() -> dict[str, Any]:
        perfs: list[CallAgentPerformance] = []
        meta_rows: list[dict[str, Any]] = []
        has_meta = False
        for r in reports:
            ap = _extract_agent_perf_payload(r)
            if ap is not None:
                perfs.append(CallAgentPerformance.model_validate(ap))
                ident = _extract_report_identity(r)
                if any(
                    ident.get(k) is not None
                    for k in ("call_id", "id", "occurred_at", "call_type", "revision")
                ):
                    has_meta = True
                meta_rows.append(
                    {
                        "call_id": ident.get("call_id") or ident.get("id"),
                        "occurred_at": ident.get("occurred_at"),
                        "call_type": ident.get("call_type"),
                        "revision": ident.get("revision"),
                        "updated_at": ident.get("updated_at"),
                    }
                )

        if agent_id and perfs:
            return aggregate_agent_performance(
                perfs,
                agent_id=agent_id,
                call_metadata=meta_rows if has_meta else None,
            )
        return aggregate_team_performance(perfs)

    if cache:
        return precompute_and_cache(cache, key, compute, force_refresh=reanalyze)
    return compute()


def _record_fingerprint_for_history(record: dict[str, Any]) -> dict[str, Any]:
    report = record.get("report")
    results = report.get("results") if isinstance(report, dict) else None
    ap = (
        results.get("agent_performance")
        if isinstance(results, dict)
        else (report.get("agent_performance") if isinstance(report, dict) else None)
    )
    qa = results.get("qa") if isinstance(results, dict) else None
    return {
        "id": record.get("id") or record.get("call_id"),
        "revision": record.get("revision"),
        "updated_at": record.get("updated_at"),
        "status": record.get("status"),
        "customer_id": record.get("customer_id"),
        "agent_id": record.get("agent_id"),
        "assignment_status": record.get("assignment_status"),
        "assignment_source": record.get("assignment_source"),
        "agent_intervals": record.get("agent_intervals"),
        "occurred_at": record.get("occurred_at"),
        "call_type": record.get("call_type"),
        "ap_hash": _sha256_canonical(ap) if ap is not None else None,
        "qa_hash": _sha256_canonical(qa) if qa is not None else None,
    }


def precompute_server_agent_history(
    records: list[dict[str, Any]],
    *,
    agent_id: str,
    cache: AggregateCache | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    customer_id: str | None = None,
    call_type: str | None = None,
    method_version: str = DEFAULT_AGENT_METHOD_VERSION,
    reanalyze: bool = False,
) -> dict[str, Any]:
    """Compute or return cached verified agent history from stored CallStore records."""
    from .agent_performance import aggregate_agent_history
    from .core.call_identity import normalize_call_type, parse_aware_timestamp_utc

    from_utc = parse_aware_timestamp_utc(from_ts)
    to_utc = parse_aware_timestamp_utc(to_ts)
    norm_type = normalize_call_type(call_type)

    summaries = sorted(
        (_record_fingerprint_for_history(r) for r in records if isinstance(r, dict)),
        key=lambda item: (
            str(item.get("id") or ""),
            int(item.get("revision") or 0),
            str(item.get("updated_at") or ""),
        ),
    )
    material = {
        "version": AGGREGATE_CACHE_VERSION,
        "kind": "server_agent_history",
        "agent_id": agent_id,
        "from_utc": from_utc.isoformat() if from_utc is not None else None,
        "to_utc": to_utc.isoformat() if to_utc is not None else None,
        "customer_id": customer_id,
        "call_type": norm_type,
        "method_version": method_version,
        "record_count": len(summaries),
        "records": summaries,
    }
    digest = _sha256_canonical(material)[:32]
    key = f"agent:{agent_id}:{AGGREGATE_CACHE_VERSION}:{digest}"

    def compute() -> dict[str, Any]:
        return aggregate_agent_history(
            records,
            agent_id=agent_id,
            from_ts=from_utc,
            to_ts=to_utc,
            customer_id=customer_id,
            call_type=norm_type,
        )

    if cache:
        return precompute_and_cache(cache, key, compute, force_refresh=reanalyze)
    return compute()


def precompute_hot_topics(
    reports: list[Any],
    cache: AggregateCache | None = None,
    window: str = "7d",
    *,
    customer_id: str | None = None,
    time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
    method_version: str = DEFAULT_HOT_TOPICS_METHOD_VERSION,
    config_fingerprint: str | None = None,
    reanalyze: bool = False,
) -> dict[str, Any]:
    """Pre-compute hot topics (calls aggregator) with content-addressed caching."""
    from .insights_aggregator import AggregatedInsights, InsightsAggregator

    key = _build_hot_topics_key(
        reports,
        window=window,
        customer_id=customer_id,
        time_range=time_range,
        method_version=method_version,
        config_fingerprint=config_fingerprint,
    )

    def compute() -> dict[str, Any]:
        agg = InsightsAggregator()
        result: AggregatedInsights = agg.aggregate(reports)
        return result.model_dump()

    if cache:
        return precompute_and_cache(cache, key, compute, force_refresh=reanalyze)
    return compute()
