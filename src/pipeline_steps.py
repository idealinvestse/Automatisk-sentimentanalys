"""Explicit pipeline steps extracted from CallAnalysisPipeline (DEBT-10 / PIPE-01)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

from .analysis import resolve_analyzers_for_profile, run_analyzers, run_analyzers_async
from .core.models import AnalysisContext, Segment
from .core.observability import degrading_phase, phase_timer
from .core.status import get_status_reporter

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineLLMContext",
    "apply_early_pii_redaction",
    "run_registry_analyzers",
    "run_registry_analyzers_async",
    "should_use_any_llm",
    "should_run_llm_qa",
    "run_llm_holistic",
    "run_fas4_enrichment",
]


@dataclass
class PipelineLLMContext:
    """LLM routing configuration shared by Fas-4 enrichment steps."""

    profile: str
    provider: str
    use_mistral_llm: bool
    deep_analysis: bool
    llm_model: str | None
    llm_api_key: str | None
    groq_eu_residency: bool
    qa_scorecard: str = "standard_support_v1"
    llm_blocked: bool = False


def apply_early_pii_redaction(
    segments: list[Segment],
    *,
    profile_name: str,
) -> tuple[list[Segment], Any | None]:
    """Fas 4.4.1 early PII redaction before analyzers/LLM.

    GDPR safety: if the profile requires ``anonymize_before_llm`` but redaction
    fails, the returned ``PiiRedactionLog`` will have its ``error`` field set.
    Downstream LLM steps MUST check this and skip the LLM call to avoid
    forwarding unredacted PII to an external provider (see Risk 5 in the debug
    plan). Local analyzers still run on the original segments — they do not
    send data externally.
    """
    status = get_status_reporter()

    def _profile_requires_anonymization() -> bool:
        """Check if the profile has llm.anonymize_before_llm=True."""
        try:
            from .profiles import resolve_profile

            _, spec = resolve_profile(profile=profile_name)
            llm_spec = spec.get("llm", {}) or {}
            return bool(llm_spec.get("anonymize_before_llm"))
        except Exception:
            return False

    try:
        from .llm.pii_redactor import redact_segments

        seg_dicts = [s.to_dict() for s in segments]
        redacted_dicts, pii_log = redact_segments(
            seg_dicts, profile_name=profile_name, return_log=True
        )
        # Defensive: redact_segments should always return PiiRedactionLog when
        # return_log=True, but guard against unexpected dict returns.
        from .llm.schemas import PiiRedactionLog as _PiiRedactionLog

        if isinstance(pii_log, _PiiRedactionLog):
            if pii_log.total_redacted > 0:
                logger.info(
                    "PII redaction (early): %d events, types=%s",
                    pii_log.total_redacted,
                    pii_log.types_redacted,
                )
                status.info(
                    "pipeline",
                    "pii_redact",
                    f"PII-redigerade {pii_log.total_redacted} händelser",
                    types=pii_log.types_redacted,
                )
            if pii_log.applied_to_local or pii_log.total_redacted > 0:
                segments = [Segment.from_dict(d) for d in redacted_dicts]
        return segments, pii_log
    except Exception as exc:
        requires_anon = _profile_requires_anonymization()
        if requires_anon:
            logger.error(
                "Early PII redaction FAILED but profile '%s' requires anonymize_before_llm. "
                "LLM enrichment will be SKIPPED to protect PII. Error: %s",
                profile_name,
                exc,
            )
            status.warn(
                "pipeline",
                "pii_redact",
                f"PII-redigering misslyckades (anonymisering krävs) — LLM hoppas över: {exc}",
            )
            from .llm.schemas import PiiRedactionLog

            failure_log = PiiRedactionLog(
                events=[],
                total_redacted=0,
                types_redacted=[],
                applied_to_local=False,
                profile=profile_name,
                error=str(exc) or type(exc).__name__,
            )
            return segments, failure_log
        logger.debug("Early PII redaction skipped (not required): %s", exc)
        status.warn("pipeline", "pii_redact", f"PII-redigering hoppades över: {exc}")
        return segments, None


async def run_registry_analyzers_async(
    segments: list[Segment],
    *,
    profile: str,
    selected_analyzers: list[str] | None,
    analyzer_configs: dict[str, dict[str, Any]],
    transcript: Any | None = None,
    skip_llm_superseded: bool = False,
    allow_heuristic_superseded: bool = False,
) -> dict[str, Any]:
    """Async registry execution for FastAPI routes."""
    ctx = AnalysisContext(transcript=transcript, segments=segments)
    resolved = resolve_analyzers_for_profile(profile, explicit_selected=selected_analyzers)
    return await run_analyzers_async(
        ctx,
        selected=resolved,
        analyzer_configs=analyzer_configs,
        skip_llm_superseded=skip_llm_superseded,
        allow_heuristic_superseded=allow_heuristic_superseded,
    )


def run_registry_analyzers(
    segments: list[Segment],
    *,
    profile: str,
    selected_analyzers: list[str] | None,
    analyzer_configs: dict[str, dict[str, Any]],
    async_mode: bool = False,
    transcript: Any | None = None,
    skip_llm_superseded: bool = False,
    allow_heuristic_superseded: bool = False,
) -> dict[str, Any]:
    """Run the analyzer registry on segments (sync entry point)."""
    ctx = AnalysisContext(transcript=transcript, segments=segments)
    resolved = resolve_analyzers_for_profile(profile, explicit_selected=selected_analyzers)
    return run_analyzers(
        ctx,
        selected=resolved,
        analyzer_configs=analyzer_configs,
        async_mode=async_mode,
        skip_llm_superseded=skip_llm_superseded,
        allow_heuristic_superseded=allow_heuristic_superseded,
    )


def _segments_to_dicts(segments: list[Segment] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    seg_dicts: list[dict[str, Any]] = []
    for segment in segments:
        if isinstance(segment, dict):
            seg_dicts.append(segment)
        else:
            seg_dicts.append(segment.to_dict())
    return seg_dicts


def should_use_mistral_llm(segments: list, ctx: PipelineLLMContext) -> bool:
    """Decision logic for hybrid path (profile + length + confidence + explicit flags)."""
    if ctx.llm_blocked:
        return False
    if ctx.deep_analysis or ctx.use_mistral_llm:
        return True
    return ctx.profile in {"callcenter", "call", "customer_service"} and len(segments) >= 6


def should_use_groq_llm(segments: list, ctx: PipelineLLMContext) -> bool:
    """Decision logic for Groq hybrid path."""
    if ctx.llm_blocked or ctx.provider != "groq":
        return False
    if ctx.deep_analysis or ctx.use_mistral_llm:
        return True
    return ctx.profile in {"callcenter", "call", "customer_service"} and len(segments) >= 6


def should_use_any_llm(segments: list, ctx: PipelineLLMContext) -> bool:
    """Unified decision: should we use ANY LLM path based on provider?"""
    if ctx.provider == "groq":
        return should_use_groq_llm(segments, ctx)
    return should_use_mistral_llm(segments, ctx)


_LLM_QA_NO_RETRY_REASONS = frozenset(
    {
        "missing_api_key",
        "ccp_failed",
        "llm_error",
        "llm_error_or_disabled",
        "groq_gdpr_gate",
        "groq_llm_error_or_disabled",
        "lmstudio_unreachable",
        "lmstudio_model_missing",
        "lmstudio_model_not_loaded",
    }
)


def _holistic_fallback_payload(
    *,
    reason: str,
    provider: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Return a holistic fallback dict with meta QA can read (no second egress)."""
    payload: dict[str, Any] = {
        "llm_used": False,
        "llm_fallback_reason": reason,
        "fallback": True,
        "meta": {
            "llm_used": False,
            "llm_fallback_reason": reason,
            "provider": provider,
        },
    }
    if error:
        payload["error"] = error
        payload["meta"]["error"] = error
    return payload


def should_run_llm_qa(
    ctx: PipelineLLMContext,
    llm_result: dict[str, Any],
    *,
    credentials_available: bool,
) -> bool:
    """Run LLM QA only after a successful holistic call, never as a retry."""
    if ctx.llm_blocked or not credentials_available:
        return False
    if not isinstance(llm_result, dict):
        return False
    meta_raw = llm_result.get("meta")
    meta: dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}
    if meta.get("llm_used"):
        return True
    reason = str(meta.get("llm_fallback_reason") or llm_result.get("llm_fallback_reason") or "")
    if reason in _LLM_QA_NO_RETRY_REASONS:
        return False
    if llm_result.get("error") or llm_result.get("fallback") or meta.get("llm_used") is False:
        return False
    return bool(ctx.use_mistral_llm) and not llm_result


def _resolve_mistral_compat_client(
    ctx: PipelineLLMContext,
    *,
    segment_count: int,
) -> tuple[Any, str | None]:
    """Client used by holistic and QA for every provider except Groq.

    Router profiles must stay on ``RouterBackedClient``. Falling through to
    ``ConversationMistralAnalyzer()`` would silently construct OpenRouter.
    """
    from .llm.client_factory import resolve_llm_client

    provider = (ctx.provider or "openrouter").lower()
    model = ctx.llm_model

    if provider == "lmstudio":
        resolved = resolve_llm_client(
            provider,
            model=model,
            api_key=ctx.llm_api_key,
        )
        return resolved.client, resolved.model

    if provider in {"auto", "free_sequential", "sv_optimal", "router"}:
        from .llm.router_client import RouterBackedClient

        profile = "sv_optimal" if provider == "sv_optimal" else "free_sequential"
        client = RouterBackedClient(profile=profile, tier="balanced", default_model=model)
        return client, model or client.default_model

    if provider in {"mistral", "nvidia", "cerebras"}:
        from .llm.openai_compat_client import OpenAICompatClient
        from .llm.provider_secrets import get_provider_api_key, load_provider_config

        cfg = load_provider_config()
        spec = (cfg.get("providers") or {}).get(provider) or {}
        curated = (spec.get("curated_sv") or {}) if isinstance(spec.get("curated_sv"), dict) else {}
        model = model or curated.get("balanced") or curated.get("fast") or "mistral-small-latest"
        compat_client = OpenAICompatClient(
            provider=provider,
            api_key=ctx.llm_api_key or get_provider_api_key(provider, config=cfg),
            base_url=str(spec.get("base_url") or ""),
            default_model=model,
            extra_headers=dict(spec.get("headers_extra") or {}),
        )
        return compat_client, model

    resolved = resolve_llm_client(
        "openrouter",
        model=model,
        api_key=ctx.llm_api_key,
    )
    model = resolved.model
    if not model:
        from .llm.routing import RoutingTier, select_model

        model = select_model(
            RoutingTier.BALANCED,
            segment_count=segment_count,
            deep_analysis=ctx.deep_analysis or ctx.use_mistral_llm,
        )
    return resolved.client, model


def _holistic_tasks_for_results(
    base_tasks: list[str],
    results: dict[str, Any],
) -> list[str] | None:
    """Append opt-in holistic enrichment tasks only when matching local analyzers ran."""
    extras = [name for name in ("conversation_control", "call_closure") if name in results]
    if not extras:
        return None
    return [*base_tasks, *extras]


def run_mistral_holistic(
    segments: list[Segment] | list[dict[str, Any]],
    results: dict[str, Any],
    ctx: PipelineLLMContext,
) -> dict[str, Any]:
    """Call the Mistral/OpenAI-compat analyzer and return enriched result or fallback dict."""
    try:
        from .llm.mistral_analyzer import ConversationMistralAnalyzer

        role_map = results.get("role") or {}
        seg_dicts = _segments_to_dicts(segments)
        provider = (ctx.provider or "openrouter").lower()
        client, model = _resolve_mistral_compat_client(ctx, segment_count=len(seg_dicts))

        mistral = ConversationMistralAnalyzer(
            client=client,
            model=model,
            temperature=0.2 if provider == "lmstudio" else 0.15,
            max_tokens=8192 if provider == "lmstudio" else 4096,
            api_key=ctx.llm_api_key,
        )
        extra_kw: dict[str, Any] = {}
        holistic_tasks = _holistic_tasks_for_results(
            ConversationMistralAnalyzer.SUPPORTED_TASKS, results
        )
        if holistic_tasks is not None:
            extra_kw["tasks"] = holistic_tasks
        llm_out = mistral.analyze_full_conversation(
            segments=seg_dicts,
            role_map=role_map if isinstance(role_map, dict) else {},
            local_results=results,
            profile_name=ctx.profile,
            **extra_kw,
        )
        if llm_out.get("fallback"):
            llm_out["meta"] = llm_out.get("meta", {})
            llm_out["meta"]["llm_used"] = False
            llm_out["meta"]["llm_fallback_reason"] = llm_out.get("meta", {}).get(
                "fallback_reason", "llm_error_or_disabled"
            )
        else:
            llm_out.setdefault("meta", {})
            llm_out["meta"]["llm_used"] = True
        llm_out.setdefault("meta", {})
        llm_out["meta"].setdefault("provider", provider)
        return llm_out
    except Exception as exc:
        logger.warning("Mistral holistic step failed (will use local only): %s", exc)
        return _holistic_fallback_payload(
            reason="llm_error",
            provider=(ctx.provider or "openrouter"),
            error=str(exc),
        )


def run_llm_holistic(
    segments: list[Segment] | list[dict[str, Any]],
    results: dict[str, Any],
    ctx: PipelineLLMContext,
) -> dict[str, Any]:
    """Route to the correct LLM analyzer based on provider."""
    if not _llm_credentials_available(ctx):
        return {
            "llm_used": False,
            "meta": {
                "llm_used": False,
                "llm_fallback_reason": "missing_api_key",
                "provider": ctx.provider,
            },
            "fallback": True,
        }
    if (ctx.provider or "").lower() == "lmstudio":
        ready = _lmstudio_ready(ctx)
        if ready is not None:
            return ready
    if ctx.provider == "groq":
        return run_groq_holistic(segments, results, ctx)
    return run_mistral_holistic(segments, results, ctx)


def _lmstudio_ready(ctx: PipelineLLMContext) -> dict[str, Any] | None:
    """Fail fast when the local server or model is not loaded (avoid 900s hangs)."""
    try:
        from .llm.client_factory import resolve_llm_client

        resolved = resolve_llm_client(
            "lmstudio",
            model=ctx.llm_model,
            api_key=ctx.llm_api_key,
        )
        lm_client = resolved.client
        if lm_client is None:
            return _holistic_fallback_payload(
                reason="lmstudio_unreachable",
                provider="lmstudio",
            )
        status = lm_client.model_status()
        if not status.loaded:
            return _holistic_fallback_payload(
                reason="lmstudio_model_not_loaded",
                provider="lmstudio",
            )
    except Exception as exc:
        reason = getattr(exc, "error_code", None) or "lmstudio_unreachable"
        return _holistic_fallback_payload(
            reason=str(reason),
            provider="lmstudio",
            error=str(exc),
        )
    return None


def _profile_anonymize_before_llm(profile_name: str) -> bool:
    """True when the named profile requires PII redaction before any LLM egress."""
    try:
        from .profiles import resolve_profile

        _, spec = resolve_profile(profile=profile_name)
        return bool((spec.get("llm") or {}).get("anonymize_before_llm"))
    except Exception:
        return False


def _llm_credentials_available(ctx: PipelineLLMContext) -> bool:
    """True when a provider API key is available (ctx override or env/file)."""
    if ctx.llm_api_key:
        return True
    provider = (ctx.provider or "openrouter").lower()
    if provider == "lmstudio":
        return True
    if provider == "groq":
        try:
            from .llm.groq_client import get_groq_api_key

            return bool(get_groq_api_key())
        except Exception:
            return False
    if provider in {"auto", "free_sequential", "sv_optimal", "router"}:
        try:
            from .llm.provider_secrets import list_configured_providers

            return any(list_configured_providers().values())
        except Exception:
            return False
    if provider in {"mistral", "nvidia", "cerebras", "openrouter"}:
        try:
            from .llm.provider_secrets import get_provider_api_key

            return bool(
                get_provider_api_key(provider if provider != "openrouter" else "openrouter")
            )
        except Exception:
            return False
    try:
        from .llm.openrouter_client import get_openrouter_api_key

        return bool(get_openrouter_api_key())
    except Exception:
        return False


def run_groq_holistic(
    segments: list[Segment] | list[dict[str, Any]],
    results: dict[str, Any],
    ctx: PipelineLLMContext,
) -> dict[str, Any]:
    """Call the Groq analyzer (if available) and return enriched result or fallback dict.

    GDPR gate: groq_eu_residency must be True or anonymize_before_llm must be active.
    """
    try:
        from .llm.groq_analyzer import GroqAnalyzer

        role_map = results.get("role") or {}
        seg_dicts = _segments_to_dicts(segments)
        pii_info = results.get("pii_redaction")
        pii_redacted = bool(isinstance(pii_info, dict) and pii_info.get("total_redacted", 0) > 0)
        profile_anon = _profile_anonymize_before_llm(ctx.profile)

        if not ctx.groq_eu_residency and not pii_redacted and not profile_anon:
            logger.warning(
                "GROQ GDPR GATE: groq_eu_residency=OFF and no PII redaction detected. "
                "Groq data centers are US/Saudi Arabia (no EU hosting). "
                "Falling back to local analysis only."
            )
            return {
                "llm_used": False,
                "meta": {
                    "llm_used": False,
                    "llm_fallback_reason": "groq_gdpr_gate",
                    "provider": "groq",
                },
            }

        groq_analyzer = GroqAnalyzer(
            model=ctx.llm_model,
            api_key=ctx.llm_api_key,
            groq_eu_residency=ctx.groq_eu_residency,
        )
        extra_kw: dict[str, Any] = {}
        holistic_tasks = _holistic_tasks_for_results(GroqAnalyzer.SUPPORTED_TASKS, results)
        if holistic_tasks is not None:
            extra_kw["tasks"] = holistic_tasks
        llm_out = groq_analyzer.analyze_full_conversation(
            segments=seg_dicts,
            role_map=role_map if isinstance(role_map, dict) else {},
            local_results=results,
            profile_name=ctx.profile,
            anonymize_before_llm=pii_redacted,
            **extra_kw,
        )
        if llm_out.get("fallback"):
            llm_out["meta"] = llm_out.get("meta", {})
            llm_out["meta"]["llm_used"] = False
            llm_out["meta"]["llm_fallback_reason"] = llm_out.get("meta", {}).get(
                "fallback_reason", "groq_llm_error_or_disabled"
            )
        else:
            llm_out.setdefault("meta", {})
            llm_out["meta"]["llm_used"] = True
            llm_out["meta"]["provider"] = "groq"
        return llm_out
    except Exception as exc:
        logger.warning("Groq holistic step failed (will use local only): %s", exc)
        return _holistic_fallback_payload(
            reason="llm_error",
            provider="groq",
            error=str(exc),
        )


def run_fas4_enrichment(
    segments: list[Segment],
    results: dict[str, Any],
    ctx: PipelineLLMContext,
) -> dict[str, Any]:
    """Run Fas 4 enrichment steps shared by audio and segment analysis."""
    from dataclasses import replace

    from .core.metrics import timed_pipeline
    from .core.tracing import span

    pii_info = results.get("pii_redaction")
    if isinstance(pii_info, dict) and pii_info.get("error"):
        ctx = replace(ctx, llm_blocked=True, use_mistral_llm=False, deep_analysis=False)

    use_llm = should_use_any_llm(segments or [], ctx)
    status = get_status_reporter()
    status.phase("pipeline", "fas4_enrichment", "Startar Fas 4-enrichment", use_llm=use_llm)
    with (
        timed_pipeline("fas4_enrichment", ctx.profile, use_llm),
        span("fas4_enrichment", profile=ctx.profile, use_llm=use_llm),
    ):
        return _run_fas4_enrichment_body(segments, results, ctx)


def _run_fas4_enrichment_body(
    segments: list[Segment],
    results: dict[str, Any],
    ctx: PipelineLLMContext,
) -> dict[str, Any]:
    """Inner Fas 4 enrichment (timed by caller)."""
    status = get_status_reporter()
    role_res = results.get("role") or {}
    role_map = role_res.get("roles", role_res) if isinstance(role_res, dict) else {}

    with degrading_phase(
        "pipeline",
        "agent_performance",
        results=results,
        result_key="agent_performance",
    ):
        from .agent_performance import compute_call_agent_performance

        sent_res = results.get("sentiment") or []
        agent_perf = compute_call_agent_performance(
            segments=cast(list[dict[str, Any] | Segment], segments or []),
            role_map=role_map if isinstance(role_map, dict) else {},
            sentiment_results=sent_res,
            profile_name=ctx.profile,
        )
        results["agent_performance"] = agent_perf.model_dump()
        local_assess = {
            "status": agent_perf.agent.status,
            "status_reason": agent_perf.agent.status_reason,
            "empathy_score": agent_perf.agent.empathy_score,
            "compliance_flags": agent_perf.agent.compliance_flags,
            "strengths": [],
            "weaknesses": [],
            "specific_coaching_recommendations": [],
            "overall_assessment": None,
            "source": "local_rules_fas4.1",
            "talk_listen_ratio": agent_perf.agent.talk_listen_ratio,
            "intervention_count": agent_perf.agent.intervention_count,
            "metrics_v2": {
                k: v.model_dump() for k, v in (agent_perf.agent.metrics_v2 or {}).items()
            },
            "evidence_spans": [],
        }
        results["agent_assessment_local"] = local_assess
        results["agent_assessment"] = local_assess
        results["customer_metrics"] = agent_perf.customer.model_dump()
        emp_s = (
            f"{agent_perf.agent.empathy_score:.2f}"
            if agent_perf.agent.empathy_score is not None
            else "n/a"
        )
        talk_s = (
            f"{agent_perf.agent.talk_ratio:.2f}"
            if agent_perf.agent.talk_ratio is not None
            else "n/a"
        )
        logger.info(
            "Fas 4.1 agent_performance computed | status=%s empathy=%s flags=%s talk_ratio=%s",
            agent_perf.agent.status,
            emp_s,
            agent_perf.agent.compliance_flags,
            talk_s,
        )

    llm_result: dict[str, Any] = {}
    deep_wanted = should_use_any_llm(segments or [], ctx)
    if deep_wanted:
        from .analysis.ccp import ccp_result_to_dict, evaluate_deep_path_ccps

        ccp = evaluate_deep_path_ccps(segments or [], results)
        results["deep_path_ccp"] = ccp_result_to_dict(ccp)
        if not ccp.passed:
            logger.warning(
                "Deep path blocked by CCP failure: %s — discarding LLM call",
                ccp.failed_names(),
            )
            llm_result = {
                "llm_used": False,
                "meta": {
                    "llm_used": False,
                    "llm_fallback_reason": "ccp_failed",
                    "ccp_failed": ccp.failed_names(),
                },
            }
            results["llm"] = llm_result
        else:
            with phase_timer("pipeline", "llm_holistic", provider=ctx.provider):
                llm_result = run_llm_holistic(segments or [], results, ctx)
            results["llm"] = llm_result
            if llm_result.get("meta", {}).get("llm_used"):
                logger.info(
                    "Pipeline used %s LLM for holistic analysis (model=%s, cached=%s)",
                    ctx.provider,
                    llm_result.get("meta", {}).get("model"),
                    llm_result.get("meta", {}).get("cached"),
                )
                from .analysis.provenance import apply_llm_overrides_with_provenance
                from .core.conversation_control import reconcile_control_and_closure_with_llm

                apply_llm_overrides_with_provenance(results, llm_result)
                reconcile_control_and_closure_with_llm(
                    results,
                    llm_result,
                    segments=segments or [],
                    role_map=role_map if isinstance(role_map, dict) else None,
                    profile_name=ctx.profile,
                )

    llm_assess = (results.get("llm") or {}).get("agent_assessment")
    if llm_assess and isinstance(llm_assess, dict) and llm_assess.get("empathy_score") is not None:
        if results.get("agent_assessment") is not llm_assess:
            results["agent_assessment"] = llm_assess
        logger.debug("Merged LLM agent_assessment into results (hybrid coaching available)")

    # Aspect-evidence platform + honest degradation markers
    from .analysis.aspect_platform import attach_aspect_platform
    from .analysis.deep_path import inject_unavailable_markers

    attach_aspect_platform(results)
    llm_used = bool((results.get("llm") or {}).get("meta", {}).get("llm_used"))
    inject_unavailable_markers(
        results,
        deep_path_active=deep_wanted,
        llm_used=llm_used,
    )

    with degrading_phase("pipeline", "qa_scoring", results=results, result_key="qa"):
        from .compliance_qa import score_call_with_default_scorecard

        creds_ok = deep_wanted and _llm_credentials_available(ctx)
        # Avoid retry storms: QA LLM only after a successful holistic call.
        llm_payload = results.get("llm")
        llm_for_qa: dict[str, Any] = llm_payload if isinstance(llm_payload, dict) else {}
        use_llm_qa = should_run_llm_qa(
            ctx,
            llm_for_qa,
            credentials_available=creds_ok,
        )
        qa_analyzer: Any | None = None
        if use_llm_qa:
            if (ctx.provider or "").lower() == "groq":
                from .llm.groq_analyzer import GroqAnalyzer

                qa_analyzer = GroqAnalyzer(
                    model=ctx.llm_model,
                    api_key=ctx.llm_api_key,
                    groq_eu_residency=ctx.groq_eu_residency,
                )
            else:
                from .llm.mistral_analyzer import ConversationMistralAnalyzer

                qa_client, qa_model = _resolve_mistral_compat_client(
                    ctx,
                    segment_count=len(segments or []),
                )
                qa_analyzer = ConversationMistralAnalyzer(
                    client=qa_client,
                    model=qa_model,
                    api_key=ctx.llm_api_key,
                )
        qa_res = score_call_with_default_scorecard(
            segments=segments or [],
            role_map=role_map if isinstance(role_map, dict) else {},
            local_signals={
                "agent_performance": results.get("agent_performance"),
                "agent_assessment": results.get("agent_assessment"),
                "sentiment": results.get("sentiment"),
                "llm": results.get("llm"),
                **(
                    {"conversation_control": results["conversation_control"]}
                    if isinstance(results.get("conversation_control"), dict)
                    else {}
                ),
                **(
                    {"call_closure": results["call_closure"]}
                    if isinstance(results.get("call_closure"), dict)
                    else {}
                ),
            },
            profile_name=ctx.profile,
            use_llm=use_llm_qa,
            analyzer=qa_analyzer,
            scorecard_path=ctx.qa_scorecard or "standard_support_v1",
        )
        results["qa"] = qa_res
        results["compliance_qa"] = qa_res
        if isinstance(qa_res, dict) and qa_res.get("llm_criteria_used"):
            logger.info(
                "Fas 4.2 QA scoring used LLM for criteria=%s (hybrid)",
                qa_res.get("llm_criteria_used"),
            )
        if isinstance(qa_res, dict) and qa_res.get("status") == "not_evaluable":
            results.setdefault("degradation", {"mode": "honest"}).setdefault("reasons", []).append(
                "qa:not_evaluable"
            )
        raw_qa_score = qa_res.get("overall_qa_score") if isinstance(qa_res, dict) else None
        qa_score_str = f"{raw_qa_score:.1f}" if isinstance(raw_qa_score, int | float) else "n/a"
        logger.info(
            "Fas 4.2 QA complete | status=%s score=%s passed=%s risk=%s",
            qa_res.get("status") if isinstance(qa_res, dict) else "?",
            qa_score_str,
            qa_res.get("passed") if isinstance(qa_res, dict) else None,
            qa_res.get("risk_level") if isinstance(qa_res, dict) else "?",
        )

    raw_hol_meta = llm_result.get("meta") if isinstance(llm_result, dict) else None
    hol_meta: dict[str, Any] = raw_hol_meta if isinstance(raw_hol_meta, dict) else {}
    hol_calls = (
        int(hol_meta.get("llm_calls", 0 if hol_meta.get("cached") else 1))
        if hol_meta.get("llm_used")
        else 0
    )
    hol_cost = float(hol_meta.get("cost_usd") or 0.0) if hol_meta.get("llm_used") else 0.0
    raw_qa_dict = results.get("qa")
    qa_dict: dict[str, Any] = raw_qa_dict if isinstance(raw_qa_dict, dict) else {}
    qa_calls = int(qa_dict.get("llm_call_count") or 0)
    qa_cost = float(qa_dict.get("llm_cost_usd") or 0.0)
    results["llm_telemetry"] = {
        "llm_calls": 0 if ctx.llm_blocked else (hol_calls + qa_calls),
        "holistic_llm_calls": 0 if ctx.llm_blocked else hol_calls,
        "qa_llm_calls": 0 if ctx.llm_blocked else qa_calls,
        "cost_usd": 0.0 if ctx.llm_blocked else round(hol_cost + qa_cost, 6),
        "cached": bool(hol_meta.get("cached", False)),
        "prompt_version": hol_meta.get("prompt_version"),
        "validation_method_version": hol_meta.get("validation_method_version", "llm_evidence_v2"),
        "accepted_recommendations": int(hol_meta.get("accepted_recommendations") or 0),
        "rejected_recommendations_count": int(hol_meta.get("rejected_recommendations_count") or 0),
        "rejection_reasons": list(hol_meta.get("rejection_reasons") or []),
        "qa_rejected_judgments": list(qa_dict.get("llm_rejected_judgments") or []),
    }

    with degrading_phase("pipeline", "alerting", results=results, result_key="alerts"):
        from .alerting import run_alerts_on_results

        alerts = run_alerts_on_results(results)
        if alerts:
            results["alerts"] = alerts
            status.info("pipeline", "alerting", f"{len(alerts)} alerts utlösta")
            logger.info("Fas 4.4.2 alerts triggered: %d (highest severity in first)", len(alerts))

    from .coaching_v2 import build_coaching_v2

    results["coaching_v2"] = build_coaching_v2(
        results,
        segments=segments,
        llm_result=llm_result,
    )

    return llm_result
