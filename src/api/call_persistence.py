"""Server-owned call artifacts and provenance for the operator pilot."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastapi import Request

from ..caching import AggregateCache
from ..core.call_identity import collect_record_agent_ids
from ..customers import CustomerContext
from .call_store import CallStore, call_idempotency_key, content_fingerprint, new_call_id
from .schemas import CustomerRef
from .settings import get_api_settings

logger = logging.getLogger(__name__)


def get_call_store(request: Request) -> CallStore:
    """Return the app-scoped :class:`CallStore`, creating it on first use."""
    store = getattr(request.app.state, "call_store", None)
    if store is None:
        store = CallStore(get_api_settings().state_dir)
        request.app.state.call_store = store
    return store


def invalidate_agent_caches(cache: AggregateCache | None, agent_ids: Iterable[str]) -> None:
    """Invalidate per-agent and team aggregate cache entries affected by call mutations."""
    if cache is None:
        return
    unique = sorted({aid.strip() for aid in agent_ids if isinstance(aid, str) and aid.strip()})
    for aid in unique:
        cache.invalidate(f"agent:{aid}:")
    if unique:
        cache.invalidate("agent:team:")


def customer_ref(ctx: CustomerContext | None) -> CustomerRef | None:
    """API-facing customer identity (routing context, not authentication)."""
    if ctx is None:
        return None
    return CustomerRef(
        customer_id=ctx.customer_id,
        display_name=ctx.display_name,
        analyzer_profile=ctx.analyzer_profile,
        registry_version=ctx.registry_version,
        config_fingerprint=ctx.config_fingerprint,
    )


def customer_meta(ctx: CustomerContext | None) -> dict[str, Any] | None:
    """JSON-ready frozen customer context for job/call meta."""
    if ctx is None:
        return None
    return ctx.model_dump(mode="json")


def report_as_dict(report: Any) -> dict[str, Any]:
    """Best-effort JSON payload from a pipeline report or test double."""
    to_dict = getattr(report, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, dict):
            return payload
    results = getattr(report, "results", None)
    return {"results": results if isinstance(results, dict) else {}}


def fail_reason_from_exc(exc: BaseException) -> str:
    """Stable provenance code; avoid dumping exception text that may contain paths."""
    code = getattr(exc, "error_code", None)
    if isinstance(code, str) and code.strip():
        return code.strip()
    return type(exc).__name__


def persist_call_artifact(
    store: CallStore,
    *,
    status: str,
    transcript: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    customer: CustomerContext | None = None,
    original_filename: str | None = None,
    audio_path: str | None = None,
    route: str,
    call_id: str | None = None,
    fail_reason: str | None = None,
    extra_meta: dict[str, Any] | None = None,
    agent_id: str | None = None,
    assignment_status: str | None = None,
    assignment_source: str | None = None,
    agent_intervals: list[dict[str, Any]] | None = None,
    occurred_at: str | None = None,
    call_type: str | None = None,
    assigned_by: str | None = None,
    cache: AggregateCache | None = None,
) -> dict[str, Any]:
    """Persist transcript and/or report with customer provenance and server assignment.

    Idempotent on ``customer_id + source + config_fingerprint``. A matching
    existing record is updated in place (same server-issued id).
    """
    source = original_filename or (audio_path or "")
    fingerprint = customer.config_fingerprint if customer is not None else None
    customer_id = customer.customer_id if customer is not None else None
    key = call_idempotency_key(customer_id, source, fingerprint)
    # AUD-06: content-scoped reuse. Same key + same transcript reuses the
    # call; same key + different transcript is a NEW call, never a merge of
    # the new transcript with the old report. Report-only updates (no
    # transcript) reuse the first matching call.
    input_fp = content_fingerprint(transcript) if transcript is not None else None
    existing: dict[str, Any] | None = store.get(call_id) if call_id else None
    if existing is None and call_id is None and key:
        candidates = store.find_all_by_idempotency(key)
        if input_fp is not None:
            for cand in candidates:
                cand_fp = cand.get("input_fingerprint")
                if cand_fp == input_fp:
                    existing = cand
                    break
                if (
                    cand_fp is None
                    and cand.get("transcript") is not None
                    and content_fingerprint(cand["transcript"]) == input_fp
                ):
                    existing = cand
                    break
        elif candidates:
            existing = candidates[0]
    resolved_id = call_id or (existing or {}).get("id") or new_call_id()
    meta = dict(extra_meta or {})
    if customer is not None:
        meta["customer"] = customer.model_dump(mode="json")
    provenance = {
        "original_filename": original_filename,
        "audio_path": audio_path,
        "config_fingerprint": fingerprint,
        "route": route,
        "fail_reason": fail_reason,
    }
    saved = store.save(
        resolved_id,
        {
            "status": status,
            "customer_id": customer_id,
            "idempotency_key": key,
            "input_fingerprint": input_fp,
            "transcript": transcript,
            "report": report,
            "meta": meta,
            "provenance": provenance,
            "created_at": (existing or {}).get("created_at"),
            "agent_id": agent_id,
            "assignment_status": assignment_status,
            "assignment_source": assignment_source,
            "agent_intervals": agent_intervals,
            "occurred_at": occurred_at,
            "call_type": call_type,
            "assigned_by": assigned_by,
        },
        allow_assignment_override=False,
        allow_verified_create=True,
    )
    invalidate_agent_caches(cache, collect_record_agent_ids(saved))
    return saved


def persist_intake_file(
    store: CallStore | None,
    *,
    audio_path: str,
    route: str,
    status: str,
    transcript: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    customer: CustomerContext | None = None,
    error: BaseException | None = None,
    must_succeed: bool = True,
) -> dict[str, Any] | None:
    """Persist a batch/scan artifact.

    Completed/transcribed jobs require a successful store write
    (``must_succeed=True``). Failure-provenance writes are best-effort
    (``must_succeed=False``) so the original worker error stays visible.
    """
    if store is None:
        return None
    try:
        return persist_call_artifact(
            store,
            status=status,
            transcript=transcript,
            report=report,
            customer=customer,
            original_filename=Path(audio_path).name,
            audio_path=audio_path,
            route=route,
            fail_reason=fail_reason_from_exc(error) if error is not None else None,
        )
    except Exception:
        logger.exception("Failed to persist intake artifact for %s via %s", audio_path, route)
        if must_succeed:
            raise
        return None
