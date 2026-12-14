"""End-to-end call analysis pipeline for Swedish call center conversations.

Orchestrates ASR and text analysis through modular components.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from .analysis.intent_utils import intents_as_tuples
from .core.errors import ASR_EMPTY_TRANSCRIPT, TranscriptionError
from .core.models import CallAnalysisReport, Segment, Transcript
from .core.status import get_status_reporter
from .core.tracing import span
from .pipeline_steps import (
    PipelineLLMContext,
    apply_early_pii_redaction,
    run_fas4_enrichment,
    run_registry_analyzers,
    should_use_any_llm,
)
from .transcription.factory import resolve_preprocess_mode
from .transcription.router import AsrRouter

logger = logging.getLogger(__name__)


class CallAnalysisPipeline:
    """End-to-end pipeline for analyzing Swedish call center conversations.

    Orchestrates transcription and modular text analysis.

    Args:
        sentiment_model: HuggingFace model for sentiment analysis.
        intent_backend: 'heuristic' or 'model' for intent classification.
        diarization_backend: 'heuristic', 'pyannote', or 'sherpa_onnx' for speaker diarization.
        hf_token: HuggingFace token (required for pyannote diarization).
        device: 'cpu', 'cuda', or 'auto'.
        profile: Sentiment profile (e.g., 'callcenter', 'default').
        asr_backend: ASR backend to use ('faster' (default), 'transformers', 'whisperx').
        asr_model: ASR model name or alias (e.g., 'kb-whisper-large').
        Note: 'whisperx' provides word-level alignment and optional integrated diarization.
        use_mistral_llm: Force use of Mistral via OpenRouter for holistic analysis (Task 3.2.2).
        llm_model: Specific LLM model slug (OpenRouter or Groq, depending on provider).
        deep_analysis: Alias / stronger signal to enable the LLM deep path (profile + length + low conf heuristics also apply).
        llm_api_key: Explicit API key override (e.g. from dashboard UI).
        provider: LLM provider: 'openrouter' (default) | 'groq'.
        groq_eu_residency: GDPR gate for Groq (US/Saudi data centers).
    """

    def __init__(
        self,
        sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        intent_backend: str = "heuristic",
        diarization_backend: str
        | None = None,  # Auto (pyannote if HF token, else heuristic) when None
        hf_token: str | None = None,
        device: str = "cpu",
        profile: str = "default",
        asr_backend: str = "faster",
        asr_model: str = "kb-whisper-large",
        asr_provider: str = "local",
        cloud_fallback_local: bool = False,
        # --- LLM / Mistral (Fas 3.2) ---
        use_mistral_llm: bool = False,
        llm_model: str | None = None,
        deep_analysis: bool = False,
        # explicit override (e.g. from dashboard UI or API). Highest priority in get_openrouter_api_key.
        llm_api_key: str | None = None,
        provider: str = "openrouter",
        groq_eu_residency: bool = False,
        cache: Any | None = None,
        async_analyzers: bool = False,
        allow_heuristic_superseded: bool = False,
        qa_scorecard: str | None = None,
        customer_id: str | None = None,
        config_fingerprint: str | None = None,
        transcript_hook: Callable[[Transcript], None] | None = None,
        shadow_config: Any | None = None,
        shadow_store_dir: str | None = None,
        coaching_v2_config: Any | None = None,
        coaching_v2_store_dir: str | None = None,
    ) -> None:
        from .coaching_rollout import resolve_coaching_v2_config, resolve_coaching_v2_decision

        self._explicit_v2_profile = (profile or "").strip().lower() == "coaching_support_v2"
        self._coaching_v2_cfg = resolve_coaching_v2_config(coaching_v2_config)
        self._coaching_v2_decision = resolve_coaching_v2_decision(
            self._coaching_v2_cfg,
            profile=profile,
            explicit_v2_profile=self._explicit_v2_profile,
        )
        effective_profile = self._coaching_v2_decision.effective_profile

        self.sentiment_model = sentiment_model
        self.intent_backend = intent_backend
        self._explicit_diarization_backend = diarization_backend is not None
        self.diarization_backend = diarization_backend or "heuristic"
        self.hf_token = hf_token
        self.device = device
        self.profile = effective_profile
        self.asr_backend = asr_backend
        self.allow_heuristic_superseded = allow_heuristic_superseded
        self.asr_model = asr_model
        self.asr_provider = asr_provider
        self.cloud_fallback_local = cloud_fallback_local
        self.use_mistral_llm = use_mistral_llm
        # A policy veto must survive profile defaults and length-based routing.
        self.llm_blocked = False
        self.llm_model = llm_model
        self.deep_analysis = deep_analysis
        self.llm_api_key = llm_api_key
        self.provider = provider
        self.groq_eu_residency = groq_eu_residency
        self.async_analyzers = async_analyzers
        resolved_sc: str | None
        if (
            self._coaching_v2_decision.decision_reason
            in {
                "rollout_active_approved",
                "kill_switch_active",
            }
            and self._coaching_v2_decision.effective_qa_scorecard
        ):
            resolved_sc = self._coaching_v2_decision.effective_qa_scorecard
        else:
            resolved_sc = qa_scorecard
        if not resolved_sc:
            resolved_sc = self._coaching_v2_decision.effective_qa_scorecard
        if not resolved_sc:
            try:
                from .profiles import PROFILE_SPECS

                spec = PROFILE_SPECS.get((effective_profile or "").strip().lower(), {}) or {}
                resolved_sc = str(spec.get("qa_scorecard") or "standard_support_v1")
            except Exception:
                resolved_sc = "standard_support_v1"
        self.qa_scorecard: str = resolved_sc
        self.customer_id = customer_id
        self.config_fingerprint = config_fingerprint
        self.transcript_hook = transcript_hook
        self.shadow_config = shadow_config
        self.shadow_store_dir = shadow_store_dir
        self.coaching_v2_store_dir = coaching_v2_store_dir
        self._coaching_v2_shadow_disabled = False

        # Task 3.2.3: profile-driven LLM defaults (callcenter enables by default)
        try:
            from .profiles import resolve_profile

            _, spec = resolve_profile(profile=effective_profile)
            llm_spec = (spec or {}).get("llm", {}) or {}
            if not self.use_mistral_llm and not self.deep_analysis:
                self.use_mistral_llm = bool(llm_spec.get("enabled", False))
            # Auto-detect provider from profile config
            if self.provider == "openrouter" and llm_spec.get("provider"):
                self.provider = str(llm_spec.get("provider", "openrouter"))
            if self.llm_model is None and self.provider != "lmstudio":
                self.llm_model = llm_spec.get("default_model")
            # Groq GDPR gate from profile
            if self.provider == "groq" and not self.groq_eu_residency:
                groq_cfg = (spec or {}).get("groq", {}) or {}
                self.groq_eu_residency = bool(groq_cfg.get("groq_eu_residency", False))
        except Exception as exc:
            logger.debug("Profile resolution skipped (optional): %s", exc)

        # Fas 4.5.1: Advanced caching / pre-computation (file by default, Redis optional)
        from .caching import AggregateCache

        if cache is not None:
            self.cache = cache
        else:
            self.cache = AggregateCache(use_redis=False)  # set True + redis_url for prod

    def _build_analyzer_configs(self) -> dict[str, dict[str, Any]]:
        """Build per-analyzer configuration from pipeline settings.

        Returns:
            Mapping of analyzer name → constructor kwargs.
        """
        return {
            "sentiment": {
                "model_name": self.sentiment_model,
                "device": self.device,
            },
            "intent": {
                "backend": self.intent_backend,
            },
            "llm_judge": {
                "min_confidence": 0.6,
                "max_segments_per_call": 5,
                "max_cost_usd": 0.10,
                "provider": self.provider,
                "model": self.llm_model,
                "api_key": self.llm_api_key,
            },
        }

    def _llm_context(self) -> PipelineLLMContext:
        """Build LLM routing context for Fas-4 pipeline steps."""
        return PipelineLLMContext(
            profile=self.profile,
            provider=self.provider,
            use_mistral_llm=self.use_mistral_llm,
            deep_analysis=self.deep_analysis,
            llm_model=self.llm_model,
            llm_api_key=self.llm_api_key,
            groq_eu_residency=self.groq_eu_residency,
            qa_scorecard=self.qa_scorecard,
            llm_blocked=self.llm_blocked,
        )

    def _run_fas4_enrichment(
        self,
        segments: list[Segment],
        results: dict[str, Any],
    ) -> dict[str, Any]:
        """Run FAS 4 enrichment steps shared by audio and segment analysis.

        GDPR safety: if early PII redaction failed (``results["pii_redaction"]["error"]``
        is set), LLM enrichment is skipped to avoid leaking unredacted PII to an
        external provider. Local Fas 4 steps (agent_performance, QA rules) still run.
        """
        pii_info = results.get("pii_redaction")
        if isinstance(pii_info, dict) and pii_info.get("error"):
            logger.warning(
                "Skipping LLM enrichment: PII redaction failed (error=%s). "
                "Local Fas 4 analysis continues without LLM.",
                pii_info["error"],
            )
            ctx = self._llm_context()
            ctx.llm_blocked = True
            ctx.use_mistral_llm = False
            ctx.deep_analysis = False
            return run_fas4_enrichment(segments, results, ctx)
        return run_fas4_enrichment(segments, results, self._llm_context())

    def _build_report(
        self,
        *,
        segments: list[Segment],
        results: dict[str, Any],
        llm_result: dict[str, Any],
        proc_time: float,
        diarization: dict[str, Any] | None,
    ) -> CallAnalysisReport:
        """Build the backwards-compatible report object."""
        return CallAnalysisReport(
            segments=[s.to_dict() for s in segments],
            sentiment_results=results.get("sentiment", []),
            intent_results=intents_as_tuples(results.get("intent", [])),
            diarization=diarization,
            summary=results.get("summary", {}),
            topics=results.get("topics", {}),
            insights=results.get("insights", {}),
            risks=results.get("predictive", {}),
            processing_time_s=proc_time,
            results=results,
            llm=llm_result,
        )

    def _run_local_analysis(
        self,
        segments: list[Segment],
        *,
        selected_analyzers: list[str] | None,
        transcript: Any | None = None,
    ) -> tuple[list[Segment], dict[str, Any], Any | None]:
        """Run early redaction and registry analyzers on a segment list."""
        status = get_status_reporter()
        with span("pii_redact", segment_count=len(segments)):
            status.phase("pipeline", "pii_redact", "PII-redigering", segment_count=len(segments))
            redacted_segments, pii_log = apply_early_pii_redaction(
                segments,
                profile_name=self.profile,
            )

        from .analysis.ccp import select_analyzers_runtime
        from .analysis.registry import resolve_analyzers_for_profile

        prior = resolve_analyzers_for_profile(self.profile, explicit_selected=selected_analyzers)
        n_segs = len(redacted_segments or [])
        # Living routing: YAML is prior. Explicit caller selection wins as the prior base;
        # segment-count trim/expand still applies so short calls stay lean.
        pre_selected = select_analyzers_runtime(prior, segment_count=n_segs)
        ctx = self._llm_context()
        if pii_log is not None and pii_log.error:
            ctx.llm_blocked = True
        # The judge runs before holistic checks and only supports these clients.
        block_judge = ctx.llm_blocked or ctx.provider not in {"openrouter", "groq", "lmstudio"}
        if block_judge:
            pre_selected = [name for name in pre_selected if name != "llm_judge"]

        with span("run_analyzers", profile=self.profile):
            status.phase(
                "pipeline",
                "run_analyzers",
                "Kör analyzer-registry",
                segment_count=n_segs,
            )
            skip_llm = should_use_any_llm(redacted_segments or [], ctx)
            allow_heur = getattr(self, "allow_heuristic_superseded", False)
            results = run_registry_analyzers(
                redacted_segments,
                profile=self.profile,
                selected_analyzers=pre_selected,
                analyzer_configs=self._build_analyzer_configs(),
                async_mode=self.async_analyzers,
                transcript=transcript,
                skip_llm_superseded=skip_llm,
                allow_heuristic_superseded=allow_heur,
            )

        # Second pass: expand from intent/risk signals discovered in pass 1
        runtime = select_analyzers_runtime(
            prior,
            segment_count=n_segs,
            intent_results=results.get("intent"),
            compliance_risk=results.get("compliance_risk"),
            predictive=results.get("predictive"),
        )
        if block_judge:
            runtime = [name for name in runtime if name != "llm_judge"]
        already = set(pre_selected or [])
        extras = [name for name in runtime if name not in already]
        if extras:
            status.phase(
                "pipeline",
                "run_analyzers_routing",
                "Living routing — extra analyzers",
                analyzers=extras,
            )
            extra_results = run_registry_analyzers(
                redacted_segments,
                profile=self.profile,
                selected_analyzers=extras,
                analyzer_configs=self._build_analyzer_configs(),
                async_mode=self.async_analyzers,
                transcript=transcript,
                skip_llm_superseded=skip_llm,
                allow_heuristic_superseded=allow_heur,
            )
            for key, value in extra_results.items():
                if key not in results:
                    results[key] = value

        results["analyzer_routing"] = {
            "profile_prior": prior,
            "pre_selected": pre_selected,
            "runtime_selected": runtime,
            "extras_run": extras,
            "segment_count": n_segs,
            "applied": True,
        }

        if pii_log is not None and (pii_log.total_redacted > 0 or pii_log.error):
            results["pii_redaction"] = pii_log.model_dump()

        # Aspect platform + honest markers even when Fas4 enrichment is skipped
        from .analysis.aspect_platform import attach_aspect_platform
        from .analysis.deep_path import inject_unavailable_markers

        attach_aspect_platform(results)
        inject_unavailable_markers(results, deep_path_active=skip_llm, llm_used=False)
        diarization = getattr(transcript, "diarization", None)
        if isinstance(diarization, dict) and (
            diarization.get("backend") in {"heuristic", "failed"}
            or diarization.get("speaker_assigned") is False
        ):
            backend_name = str(diarization.get("backend") or "unknown")
            results["degradation"].setdefault("reasons", []).append(f"diarization:{backend_name}")
        role_result = results.get("role")
        if isinstance(role_result, dict) and redacted_segments:
            roles = role_result.get("roles") or {}
            if not isinstance(roles, dict) or any(
                roles.get(seg.speaker) not in {"agent", "customer"} for seg in redacted_segments
            ):
                results["degradation"].setdefault("reasons", []).append("role:unknown")
        sentiment = results.get("sentiment")
        if isinstance(sentiment, list) and any(
            isinstance(row, dict) and row.get("fallback") for row in sentiment
        ):
            results["degradation"].setdefault("reasons", []).append("sentiment:unavailable")

        from .core.word_turns import build_word_turns

        role_map = role_result.get("roles") if isinstance(role_result, dict) else None
        results["word_turns"] = build_word_turns(redacted_segments, role_map=role_map)

        return redacted_segments, results, pii_log

    def analyze_audio(
        self,
        audio_path: str,
        num_speakers: int | None = 2,
        language: str = "sv",
        run_diarization: bool = True,
        selected_analyzers: list[str] | None = None,
        hotwords: list[str] | None = None,
        initial_prompt: str | None = None,
        preprocess: bool = False,
        preprocess_mode: str | None = None,
        strict_asr: bool = True,
    ) -> CallAnalysisReport:
        """Analyze a call from an audio file.

        Args:
            audio_path: Path to audio file.
            num_speakers: Expected number of speakers.
            language: Language code for ASR.
            run_diarization: Whether to run speaker diarization.
            selected_analyzers: Optional list of analyzer names to run. Runs all by default.
            strict_asr: If True (default), re-raise ASR failures and reject empty
                transcripts. Pass False only for explicit library degrade experiments.

        Returns:
            CallAnalysisReport with full analysis.
        """
        import copy

        from .diarization_shadow import (
            ShadowDiffStore,
            resolve_effective_diarization_decision,
            resolve_shadow_config,
            run_shadow_comparison,
        )

        t0 = time.time()
        status = get_status_reporter()
        status.phase("pipeline", "load_audio", f"Laddar ljud: {audio_path}")

        shadow_decision = None
        resolved_shadow_cfg = None
        if self.asr_provider == "local" and run_diarization:
            resolved_shadow_cfg = resolve_shadow_config(self.shadow_config)
            explicit_backend = (
                self.diarization_backend if self._explicit_diarization_backend else None
            )
            shadow_decision = resolve_effective_diarization_decision(
                audio_path,
                config=resolved_shadow_cfg,
                asr_backend=self.asr_backend,
                asr_model=self.asr_model,
                explicit_backend=explicit_backend,
                explicit_num_speakers=num_speakers,
            )

        # 1. Transcribe and optionally diarize
        with span("transcribe", backend=self.asr_backend, model=self.asr_model):
            status.phase(
                "pipeline",
                "transcribe",
                "Transkriberar ljud",
                backend=self.asr_backend,
                model=self.asr_model,
            )
            try:
                resolved_preprocess_mode = resolve_preprocess_mode(
                    preprocess=preprocess,
                    preprocess_mode=preprocess_mode,
                    profile=self.profile,
                )
                transcribe_kwargs: dict[str, Any] = {
                    "provider": self.asr_provider,
                    "backend": self.asr_backend,
                    "model_name": self.asr_model,
                    "device": self.device,
                    "cloud_fallback_local": self.cloud_fallback_local,
                    "language": language,
                    "diarize": run_diarization,
                    "num_speakers": num_speakers,
                    "hotwords": hotwords,
                    "initial_prompt": initial_prompt,
                    "preprocess": preprocess,
                    "preprocess_mode": resolved_preprocess_mode,
                }
                if shadow_decision is not None:
                    transcribe_kwargs["diarization_backend"] = shadow_decision.effective_backend
                    transcribe_kwargs["num_speakers"] = shadow_decision.effective_num_speakers
                elif self.asr_provider == "local" and self._explicit_diarization_backend:
                    transcribe_kwargs["diarization_backend"] = self.diarization_backend
                transcript = AsrRouter().transcribe(audio_path, **transcribe_kwargs)
                status.info(
                    "pipeline",
                    "transcribe",
                    "Transkribering klar",
                    segment_count=len(transcript.segments),
                )
            except Exception as e:
                logger.error(
                    "Transcription or ASR initialization failed for %s: %s",
                    audio_path,
                    e,
                    exc_info=True,
                )
                status.error("pipeline", "transcribe", f"Transkribering misslyckades: {e}")
                if strict_asr:
                    raise

                transcript = Transcript(
                    model=self.asr_model,
                    backend=self.asr_backend,
                    language=language,
                    duration=0.0,
                    processing_time=0.0,
                    segments=[],
                    diarization={"segments": [], "backend": "failed", "error": str(e)},
                )

        has_speech = any(
            str(getattr(segment, "text", "") or "").strip()
            for segment in (transcript.segments or [])
        )
        if strict_asr and not has_speech:
            raise TranscriptionError(
                "Transcription contained no speech that can be analyzed.",
                error_code=ASR_EMPTY_TRANSCRIPT,
            )

        if has_speech and self.transcript_hook is not None:
            self.transcript_hook(transcript)

        primary_transcript_snapshot = (
            copy.deepcopy(transcript)
            if shadow_decision is not None and shadow_decision.run_shadow and has_speech
            else None
        )

        # --- Fas 4.4.1: Early PII Redaction (before ANY local analyzers or LLM) ---
        transcript.segments, results, _pii_log = self._run_local_analysis(
            transcript.segments,
            selected_analyzers=selected_analyzers,
            transcript=transcript,
        )

        proc_time = round(time.time() - t0, 2)
        with span("fas4_enrichment", profile=self.profile):
            status.phase("pipeline", "fas4_enrichment", "Fas 4-enrichment")
            llm_result = self._run_fas4_enrichment(transcript.segments or [], results)
        status.phase("pipeline", "complete", "Analys klar", processing_time_s=proc_time)
        report = self._build_report(
            segments=transcript.segments,
            results=results,
            llm_result=llm_result,
            proc_time=proc_time,
            diarization=transcript.diarization,
        )

        if (
            shadow_decision is not None
            and shadow_decision.run_shadow
            and primary_transcript_snapshot is not None
        ):
            try:
                resolved_store_dir = self.shadow_store_dir or (
                    resolved_shadow_cfg.store_dir if resolved_shadow_cfg is not None else ""
                )
                store = ShadowDiffStore(store_dir=resolved_store_dir or None)
                run_shadow_comparison(
                    audio_path=audio_path,
                    primary_transcript=primary_transcript_snapshot,
                    primary_report=report,
                    decision=shadow_decision,
                    profile=self.profile,
                    qa_scorecard=self.qa_scorecard,
                    device=self.device,
                    store=store,
                )
            except Exception as exc:
                logger.warning("P6 shadow comparison skipped cleanly due to error: %s", exc)

        if (
            has_speech
            and self._coaching_v2_decision.run_shadow
            and not self._coaching_v2_shadow_disabled
        ):
            try:
                from .coaching_rollout import (
                    CoachingShadowDiffStore,
                    run_coaching_v2_shadow_comparison,
                )

                cv2_store = CoachingShadowDiffStore(
                    store_dir=self.coaching_v2_store_dir or self._coaching_v2_cfg.store_dir or None
                )
                run_coaching_v2_shadow_comparison(
                    segments=transcript.segments,
                    primary_report=report,
                    decision=self._coaching_v2_decision,
                    device=self.device,
                    store=cv2_store,
                )
            except Exception as exc:
                logger.warning("coaching_v2 shadow comparison skipped safely: %s", exc)

        return report

    def analyze_segments(
        self,
        segments: list[dict[str, Any]],
        selected_analyzers: list[str] | None = None,
    ) -> CallAnalysisReport:
        """Analyze pre-existing transcript segments.

        Args:
            segments: List of dicts with 'text' key and optionally 'speaker'.
            selected_analyzers: Optional list of analyzer names to run. Runs all by default.

        Returns:
            CallAnalysisReport with full analysis.
        """
        t0 = time.time()
        status = get_status_reporter()
        status.phase("pipeline", "analyze_segments", "Analyserar segment", count=len(segments))

        # Convert segment dicts to Segment dataclasses preserving words, properties & metadata.
        typed_segments = self._segments_from_dicts(segments)

        # --- Fas 4.4.1: Early PII Redaction (segments path, before analyzers/LLM) ---
        typed_segments, results, _pii_log = self._run_local_analysis(
            typed_segments,
            selected_analyzers=selected_analyzers,
        )

        proc_time = round(time.time() - t0, 2)
        with span("fas4_enrichment", profile=self.profile):
            status.phase("pipeline", "fas4_enrichment", "Fas 4-enrichment")
            llm_result = self._run_fas4_enrichment(typed_segments, results)
        status.phase("pipeline", "complete", "Analys klar", processing_time_s=proc_time)
        report = self._build_report(
            segments=typed_segments,
            results=results,
            llm_result=llm_result,
            proc_time=proc_time,
            diarization=None,
        )
        if (
            typed_segments
            and self._coaching_v2_decision.run_shadow
            and not self._coaching_v2_shadow_disabled
        ):
            try:
                from .coaching_rollout import (
                    CoachingShadowDiffStore,
                    run_coaching_v2_shadow_comparison,
                )

                cv2_store = CoachingShadowDiffStore(
                    store_dir=self.coaching_v2_store_dir or self._coaching_v2_cfg.store_dir or None
                )
                run_coaching_v2_shadow_comparison(
                    segments=typed_segments,
                    primary_report=report,
                    decision=self._coaching_v2_decision,
                    device=self.device,
                    store=cv2_store,
                )
            except Exception as exc:
                logger.warning("coaching_v2 shadow comparison skipped safely: %s", exc)
        return report

    def analyze_segments_partial(
        self,
        segments: list[dict[str, Any]],
        *,
        previous_results: dict[str, Any] | None = None,
        selected_analyzers: list[str] | None = None,
        reconcile: bool = False,
    ) -> CallAnalysisReport:
        """Incremental / partial analysis path (streaming-friendly).

        Supply only new turns, with the previous report's results. At reconciliation
        rerun redaction and analysis on the entire transcript, ignoring prior scores.
        """
        t0 = time.time()
        # Prefer slim local set for partial updates
        partial_selected = selected_analyzers or [
            "sentiment",
            "intent",
            "emotion",
            "negation",
            "aspect",
            "compliance_risk",
            "role",
        ]
        prior = previous_results or {}
        state = prior.get("partial")
        history = prior.get("partial_segments")
        scope = (self.profile, self.customer_id, self.config_fingerprint)
        incomplete = bool(prior) and not (
            isinstance(state, dict)
            and not state.get("incomplete")
            and state.get("scope") == list(scope)
            and isinstance(history, list)
            and len(history) == state.get("segment_count")
            and all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in history)
        )
        previous = history if isinstance(history, list) and not incomplete else []
        if reconcile and previous:
            segments = [*previous, *segments]
        typed_segments = self._segments_from_dicts(segments)

        typed_segments, results, _pii = self._run_local_analysis(
            typed_segments,
            selected_analyzers=partial_selected,
        )

        # Never pass client-supplied QA, LLM output or routing decisions to enrichment.
        merged: dict[str, Any] = {}
        for key, value in results.items():
            if key in {"aspect", "sentiment", "emotion", "intent", "negation"} and isinstance(
                value, list
            ):
                prev_raw = prior.get(key) if not reconcile and not incomplete else None
                prev_list = prev_raw if isinstance(prev_raw, list) else []
                merged[key] = list(prev_list) + list(value)
            else:
                merged[key] = value

        from .analysis.aspect_platform import attach_aspect_platform

        attach_aspect_platform(merged)
        incomplete = incomplete or bool(_pii and _pii.error)
        accumulated = [] if reconcile else list(previous)
        accumulated.extend(seg.to_dict() for seg in typed_segments)
        # Keep transcript data out of partial metadata, which is also sent to job logs.
        if not incomplete:
            merged["partial_segments"] = accumulated
        merged["partial"] = {
            "incremental": True,
            "segment_count": len(accumulated),
            "scope": list(scope),
            "incomplete": incomplete,
            "reconciled": False,
        }

        llm_result: dict[str, Any] = {}
        if reconcile and not incomplete:
            reconciled = self.reconcile_partial_with_holistic(typed_segments, merged)
            llm_result = reconciled if isinstance(reconciled, dict) else {}
            merged["partial"]["reconciled"] = True

        proc_time = round(time.time() - t0, 2)
        return self._build_report(
            segments=typed_segments,
            results=merged,
            llm_result=llm_result or {},
            proc_time=proc_time,
            diarization=None,
        )

    @staticmethod
    def _segments_from_dicts(segments: list[dict[str, Any]]) -> list[Segment]:
        """Convert dict segments to Segment dataclasses while preserving all metadata."""
        typed_segments: list[Segment] = []
        for s in segments:
            try:
                start = float(s.get("start", 0.0) or 0.0)
                end = float(s.get("end", 0.0) or 0.0)
            except (TypeError, ValueError):
                start = 0.0
                end = 0.0
            normalized = dict(s)
            normalized["start"] = start
            normalized["end"] = end
            typed_segments.append(Segment.from_dict(normalized))
        return typed_segments

    def reconcile_partial_with_holistic(
        self,
        segments: list[Segment],
        results: dict[str, Any],
    ) -> dict[str, Any]:
        """Periodic / hangup reconciliation: run Fas4 + LLM deep path on accumulated state."""
        return self._run_fas4_enrichment(segments, results)

    # ------------------------------------------------------------------
    # Fas 4.3: Explicit batch aggregation integration (Insights Aggregator)
    # ------------------------------------------------------------------
    def aggregate_insights(
        self,
        reports: list[CallAnalysisReport],
    ) -> dict[str, Any]:
        """Aggregate multiple per-call reports into cross-call insights (Fas 4.3.1).

        Explicit integration point as required by the plan:
            - Called from pipeline after collecting several CallAnalysisReport (batch jobs, dashboard backend, etc.).
            - Uses the new Pydantic AggregatedInsights (hot_topics with evidence_spans, trends, clusters, agent issues).
            - If self.use_mistral_llm / deep_analysis, passes a Mistral analyzer so that hot topic / cluster descriptions can be LLM-enriched (documented inside aggregator).
            - Output is directly mergable / storable (e.g. attach to a "batch" result or API response).

        Example usage (outside this file):
            pipe = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=True)
            reports = [pipe.analyze_audio(p) for p in call_files]
            agg = pipe.aggregate_insights(reports)
            # agg["hot_topics"] contains volume, sentiment, trend, evidence_spans + optional llm_summary

        See src/insights_aggregator.py for full details, fallbacks, caching, and privacy notes.
        """
        try:
            from .insights_aggregator import aggregate_call_reports

            mistral: Any | None = None
            if self.use_mistral_llm or self.deep_analysis:
                if self.provider == "groq":
                    from .llm.groq_analyzer import GroqAnalyzer

                    mistral = GroqAnalyzer(
                        model=self.llm_model,
                        api_key=self.llm_api_key,
                        groq_eu_residency=self.groq_eu_residency,
                    )
                    logger.info(
                        "Fas 4.3 aggregator using Groq for cluster/topic descriptions (selective)"
                    )
                else:
                    from .llm.mistral_analyzer import ConversationMistralAnalyzer

                    aggregate_client: Any = None
                    aggregate_model = self.llm_model
                    if self.provider in {"lmstudio", "mistral", "nvidia", "cerebras", "openrouter"}:
                        from .llm.client_factory import resolve_llm_client

                        resolved = resolve_llm_client(
                            self.provider,
                            model=self.llm_model,
                            api_key=self.llm_api_key,
                        )
                        aggregate_client = resolved.client
                        aggregate_model = resolved.model
                    mistral = ConversationMistralAnalyzer(
                        client=aggregate_client,
                        model=aggregate_model,
                        api_key=self.llm_api_key,
                    )
                    logger.info(
                        "Fas 4.3 aggregator using %s for cluster/topic descriptions (selective)",
                        self.provider,
                    )

            agg_dict = aggregate_call_reports(reports, mistral_analyzer=mistral)
            logger.info(
                "Fas 4.3 aggregate_insights complete | calls=%d hot_topics=%d",
                len(reports),
                len(agg_dict.get("hot_topics", [])),
            )

            # Also run alerting on aggregator output (per plan 4.4.2: trend-based alerts)
            try:
                from .alerting import AlertEngine

                eng = AlertEngine()
                agg_alerts = eng.check_from_aggregate(agg_dict)
                if agg_alerts:
                    agg_dict["alerts_from_trends"] = [
                        a.model_dump() if hasattr(a, "model_dump") else a for a in agg_alerts
                    ]
            except Exception as exc:
                logger.debug("Trend alerts skipped (non-fatal): %s", exc)

            return agg_dict
        except Exception as e:
            logger.warning("Fas 4.3 aggregate_insights failed (non-fatal): %s", e)
            return {"error": str(e), "hot_topics": [], "meta": {"num_calls": len(reports)}}

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        corpus: list[CallAnalysisReport] | list[dict] | None = None,
    ) -> dict[str, Any]:
        """Fas 4.3.2: Hybrid semantic + keyword search over call data.

        Explicit integration:
            hits = pipe.semantic_search("faktura AND låg empati", top_k=5, corpus=reports)
            # Returns Pydantic-like dict with hits containing score, highlights, evidence_spans, metadata.

        If corpus is None, builds a trivial index (not recommended for large use; pass pre-built reports).
        Uses optional embeddings/FAISS for vector part + keyword boost.
        """
        try:
            from .semantic_search import SemanticSearchEngine, build_semantic_index_from_reports

            if corpus:
                engine = build_semantic_index_from_reports(corpus)
            else:
                engine = SemanticSearchEngine()
                # minimal empty
            res = engine.search(query, top_k=top_k, filters=filters or {})
            logger.info("Fas 4.3.2 semantic_search | q=%s hits=%d", query[:50], len(res.hits))
            return res.model_dump()
        except Exception as e:
            logger.warning("Fas 4.3.2 semantic_search failed: %s", e)
            return {"query": query, "hits": [], "meta": {"error": str(e)}}

    # ------------------------------------------------------------------
    # Fas 4.5.1: Pre-computation & Advanced Caching (explicit integration)
    # ------------------------------------------------------------------
    def get_cached_agent_performance(
        self,
        agent_id: str,
        reports: list[CallAnalysisReport],
        window: str = "7d",
        *,
        reanalyze: bool = False,
        time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
        method_version: str | None = None,
    ) -> dict[str, Any]:
        """Pre-computed + cached agent metrics (Fas 4.5.1).

        Uses general AggregateCache (file/Redis). Content-addressed keys isolate
        selections by input reports, customer context, window/time range,
        configuration fingerprint, and method version.
        """
        from .caching import DEFAULT_AGENT_METHOD_VERSION, precompute_agent_aggregates

        return precompute_agent_aggregates(
            reports,
            cache=self.cache,
            agent_id=agent_id,
            window=window,
            customer_id=getattr(self, "customer_id", None),
            time_range=time_range,
            method_version=method_version or DEFAULT_AGENT_METHOD_VERSION,
            config_fingerprint=getattr(self, "config_fingerprint", None),
            reanalyze=reanalyze,
        )

    def get_cached_hot_topics(
        self,
        reports: list[CallAnalysisReport],
        window: str = "7d",
        *,
        reanalyze: bool = False,
        time_range: dict[str, Any] | tuple[str | None, str | None] | str | None = None,
        method_version: str | None = None,
    ) -> dict[str, Any]:
        """Pre-computed + cached hot topics/trends (Fas 4.5.1).

        Smart invalidation strategy documented in src/caching.py.
        """
        from .caching import DEFAULT_HOT_TOPICS_METHOD_VERSION, precompute_hot_topics

        return precompute_hot_topics(
            reports,
            cache=self.cache,
            window=window,
            customer_id=getattr(self, "customer_id", None),
            time_range=time_range,
            method_version=method_version or DEFAULT_HOT_TOPICS_METHOD_VERSION,
            config_fingerprint=getattr(self, "config_fingerprint", None),
            reanalyze=reanalyze,
        )

    def invalidate_aggregate_cache(self, prefix: str):
        """Explicit invalidation hook (call on new call data for agent or scheduled)."""
        self.cache.invalidate(prefix)
