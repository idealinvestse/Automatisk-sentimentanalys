"""Execute audio benchmark scenarios against real or dry-run sample sets."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .audio_catalog import load_catalog
from .audio_models import (
    AudioCompareReport,
    AudioRunReport,
    CompareFileResult,
    FileResult,
    ScenarioId,
)
from .audio_scenarios import resolve_samples, scenario_requires_ml

logger = logging.getLogger(__name__)

# Deepgram pay-as-you-go placeholder (USD/min); update when contract rates change.
DEEPGRAM_USD_PER_MINUTE = 0.0043


def _preview_text(text: str, max_len: int = 120) -> str:
    text = (text or "").strip().replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _aggregate_sentiment(scores: list[dict[str, Any]]) -> str | None:
    if not scores:
        return None
    first = scores[0]
    if isinstance(first, dict) and "label" in first:
        return str(first["label"])
    if isinstance(first, list) and first:
        best = max(first, key=lambda x: float(x.get("score", 0)))
        return str(best.get("label"))
    return None


def _transcript_text(transcript: object) -> str:
    segments = getattr(transcript, "segments", None) or []
    if segments:
        return " ".join((getattr(seg, "text", "") or "").strip() for seg in segments).strip()
    return getattr(transcript, "text", "") or ""


def _reference_transcript(sample: object) -> str | None:
    meta = getattr(sample, "metadata", None)
    if meta is None:
        return None
    statement = getattr(meta, "statement_text", None)
    if statement:
        return str(statement)
    extra = getattr(meta, "extra", None) or {}
    for key in ("reference_transcript", "transcript", "reference"):
        value = extra.get(key)
        if value:
            return str(value)
    return None


def _normalize_words(text: str) -> list[str]:
    return [part for part in text.strip().lower().split() if part]


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = _normalize_words(reference)
    hyp_words = _normalize_words(hypothesis)
    if not ref_words:
        return 0.0
    rows = len(ref_words) + 1
    cols = len(hyp_words) + 1
    dist = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dist[i][0] = i
    for j in range(cols):
        dist[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + cost,
            )
    return round(dist[rows - 1][cols - 1] / len(ref_words), 4)


def _estimate_cloud_cost_usd(duration_s: float | None, provider: str) -> float | None:
    if provider != "cloud" or duration_s is None:
        return None
    return round((duration_s / 60.0) * DEEPGRAM_USD_PER_MINUTE, 6)


def _require_cuda_if_requested(device: str) -> None:
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but torch.cuda.is_available() is False")


def _pipeline_transcript_text(report: object) -> str:
    segments = getattr(report, "segments", None) or []
    texts: list[str] = []
    for seg in segments:
        if isinstance(seg, dict):
            texts.append(str(seg.get("text") or "").strip())
        else:
            texts.append(str(getattr(seg, "text", "") or "").strip())
    return " ".join(texts).strip()


def _raise_if_pipeline_swallowed_cuda_oom(report: object) -> None:
    from ..transcription.oom_fallback import is_cuda_oom_error

    diarization = getattr(report, "diarization", None) or {}
    if diarization.get("backend") != "failed":
        return
    error = str(diarization.get("error") or "")
    if error and is_cuda_oom_error(RuntimeError(error)):
        raise RuntimeError(error)


def _expected_contains(sample: object) -> list[str]:
    meta = getattr(sample, "metadata", None)
    if meta is None:
        return []
    phrases = getattr(meta, "expected_transcript_contains", None) or []
    if not phrases:
        extra = getattr(meta, "extra", None) or {}
        phrases = extra.get("expected_transcript_contains") or []
    if isinstance(phrases, str):
        return [phrases] if phrases.strip() else []
    return [str(item) for item in phrases if str(item).strip()]


def _normalize_for_contains(text: str) -> str:
    return " ".join(text.casefold().split())


def _missing_expected_phrases(transcript: str, phrases: list[str]) -> list[str]:
    haystack = _normalize_for_contains(transcript)
    return [phrase for phrase in phrases if _normalize_for_contains(phrase) not in haystack]


def _assert_transcript_contract(
    transcript: str | None,
    sample: object,
    *,
    diarization: dict[str, Any] | None = None,
    allow_empty: bool = False,
) -> None:
    if diarization and diarization.get("backend") == "failed":
        raise RuntimeError(f"ASR/diarization failed: {diarization.get('error') or 'unknown'}")
    text = (transcript or "").strip()
    if not text:
        if allow_empty:
            return
        raise RuntimeError("empty transcript")
    missing = _missing_expected_phrases(text, _expected_contains(sample))
    if missing:
        raise RuntimeError(f"missing expected phrases: {missing}")


def _sample_allows_empty(sample: object) -> bool:
    meta = getattr(sample, "metadata", None)
    return bool(getattr(meta, "skip_ml", False))


def _run_asr_on_sample(
    sample_path: str,
    *,
    backend: str,
    device: str,
    language: str,
    provider: str = "local",
    model_name: str = "kb-whisper-large",
    oom_fallback: bool = True,
) -> tuple[str, float, str, bool]:
    from ..transcription.oom_fallback import transcribe_with_oom_fallback
    from ..transcription.router import AsrRouter

    _require_cuda_if_requested(device)

    start = time.time()
    router = AsrRouter()

    def _call(model: str):
        return router.transcribe(
            sample_path,
            provider=provider,
            backend=backend,
            device=device,
            language=language,
            model_name=model,
        )

    result = transcribe_with_oom_fallback(
        primary_model=model_name,
        fallback_model="kb-whisper-medium",
        allow_fallback=oom_fallback,
        transcribe_fn=_call,
    )
    elapsed = time.time() - start
    return _transcript_text(result.value), elapsed, result.model_used, result.fell_back


def _run_pipeline_on_sample(
    sample_path: str,
    *,
    backend: str,
    device: str,
    language: str,
    model_name: str = "kb-whisper-large",
    oom_fallback: bool = True,
    run_diarization: bool = False,
    profile: str = "callcenter",
    preprocess_mode: str = "callcenter",
    allow_empty: bool = False,
) -> tuple[bool, str | None, str, bool, dict[str, Any]]:
    from ..pipeline import CallAnalysisPipeline
    from ..transcription.oom_fallback import transcribe_with_oom_fallback

    _require_cuda_if_requested(device)

    def _analyze(model: str):
        pipeline = CallAnalysisPipeline(
            device=device, asr_backend=backend, asr_model=model, profile=profile
        )
        report = pipeline.analyze_audio(
            audio_path=sample_path,
            language=language,
            run_diarization=run_diarization,
            preprocess_mode=preprocess_mode,
            strict_asr=True,
        )
        _raise_if_pipeline_swallowed_cuda_oom(report)
        diarization = getattr(report, "diarization", None) or {}
        if diarization.get("backend") == "failed":
            raise RuntimeError(f"ASR/diarization failed: {diarization.get('error') or 'unknown'}")
        return report

    result = transcribe_with_oom_fallback(
        primary_model=model_name,
        fallback_model="kb-whisper-medium",
        allow_fallback=oom_fallback,
        transcribe_fn=_analyze,
    )
    text = _pipeline_transcript_text(result.value)
    diarization = getattr(result.value, "diarization", None) or {}
    if not text and not allow_empty:
        raise RuntimeError("empty transcript")
    return True, text or None, result.model_used, result.fell_back, diarization


def _run_sentiment_on_text(text: str, *, device: str) -> str | None:
    if not text.strip():
        return None
    from ..sentiment import analyze_smart

    results, _meta = analyze_smart([text], device=device)
    return _aggregate_sentiment(results)


def run_scenario(
    scenario: ScenarioId,
    *,
    audio_root: str | None = None,
    pack_ids: list[str] | None = None,
    tags: list[str] | None = None,
    emotions: list[str] | None = None,
    actors: list[str] | None = None,
    limit: int | None = None,
    subset: str | None = None,
    device: str = "cpu",
    backend: str = "faster",
    language: str | None = None,
    provider: str = "local",
    dry_run: bool = False,
    model_name: str = "kb-whisper-large",
    oom_fallback: bool = True,
) -> AudioRunReport:
    catalog = load_catalog(audio_root)
    samples = resolve_samples(
        catalog,
        scenario,
        pack_ids=pack_ids,
        tags=tags,
        emotions=emotions,
        actors=actors,
        limit=limit,
        subset=subset,
    )
    active_pack_ids = sorted({s.pack_id for s in samples})
    start = time.time()
    file_results: list[FileResult] = []
    errors: list[str] = []

    if scenario == "catalog":
        for sample in samples:
            file_results.append(
                FileResult(
                    path=sample.path,
                    relative_path=sample.relative_path,
                    pack_id=sample.pack_id,
                    metadata=sample.metadata.model_dump(),
                    ok=True,
                    expected_sentiment=sample.expected_sentiment,
                )
            )
        duration = time.time() - start
        return AudioRunReport(
            timestamp=datetime.now(UTC).isoformat(),
            scenario=scenario,
            packs=active_pack_ids,
            n_files=len(samples),
            duration_s=round(duration, 3),
            dry_run=dry_run,
            device=device,
            backend=backend,
            files=file_results,
            summary={
                "catalog_only": True,
                "file_count": len(samples),
            },
            errors=errors,
        )

    if not samples:
        errors.append("No audio samples matched the selection.")
        return AudioRunReport(
            timestamp=datetime.now(UTC).isoformat(),
            scenario=scenario,
            packs=active_pack_ids,
            n_files=0,
            duration_s=0.0,
            dry_run=dry_run,
            device=device,
            backend=backend,
            files=[],
            summary={"error": "no_samples"},
            errors=errors,
        )

    if dry_run:
        for sample in samples:
            pack = catalog.active_packs().get(sample.pack_id)
            lang = language or (pack.default_asr_language if pack else sample.language)
            file_results.append(
                FileResult(
                    path=sample.path,
                    relative_path=sample.relative_path,
                    pack_id=sample.pack_id,
                    metadata=sample.metadata.model_dump(),
                    ok=True,
                    expected_sentiment=sample.expected_sentiment,
                    language_used=lang,
                )
            )
        duration = time.time() - start
        return AudioRunReport(
            timestamp=datetime.now(UTC).isoformat(),
            scenario=scenario,
            packs=active_pack_ids,
            n_files=len(samples),
            duration_s=round(duration, 3),
            dry_run=True,
            device=device,
            backend=backend,
            files=file_results,
            summary={
                "dry_run": True,
                "selected_files": len(samples),
                "n_success": len(samples),
            },
            errors=errors,
        )

    if scenario_requires_ml(scenario):
        try:
            import torch  # noqa: F401
            from faster_whisper import WhisperModel  # noqa: F401
        except ImportError as exc:
            errors.append(f"ML dependencies missing for scenario '{scenario}': {exc}")
            return AudioRunReport(
                timestamp=datetime.now(UTC).isoformat(),
                scenario=scenario,
                packs=active_pack_ids,
                n_files=len(samples),
                duration_s=0.0,
                dry_run=False,
                device=device,
                backend=backend,
                files=[],
                summary={"error": "missing_ml_deps"},
                errors=errors,
            )

    asr_ok = 0
    pipeline_ok_count = 0
    oom_fallbacks = 0
    sentiment_pairs: list[tuple[str | None, str | None]] = []

    for sample in samples:
        pack = catalog.active_packs().get(sample.pack_id)
        lang = language or sample.language or (pack.default_asr_language if pack else "sv")
        result = FileResult(
            path=sample.path,
            relative_path=sample.relative_path,
            pack_id=sample.pack_id,
            metadata=sample.metadata.model_dump(),
            expected_sentiment=sample.expected_sentiment,
            language_used=lang,
        )
        try:
            if scenario in {"smoke", "asr", "sentiment_chain", "language_sanity"}:
                transcript, elapsed, model_used, fell_back = _run_asr_on_sample(
                    sample.path,
                    backend=backend,
                    device=device,
                    language=lang,
                    provider=provider,
                    model_name=model_name,
                    oom_fallback=oom_fallback,
                )
                result.metadata["model_used"] = model_used
                if fell_back:
                    result.metadata["oom_fell_back"] = True
                    oom_fallbacks += 1
                result.latency_s = round(elapsed, 3)
                result.transcript_preview = _preview_text(transcript)
                _assert_transcript_contract(
                    transcript, sample, allow_empty=_sample_allows_empty(sample)
                )
                result.ok = True
                asr_ok += 1
                if scenario in {"sentiment_chain", "language_sanity"}:
                    pred = _run_sentiment_on_text(transcript, device=device)
                    result.sentiment_pred = pred
                    sentiment_pairs.append((sample.expected_sentiment, pred))

            elif scenario == "pipeline":
                ok, pipeline_transcript, model_used, fell_back, diarization = (
                    _run_pipeline_on_sample(
                        sample.path,
                        backend=backend,
                        device=device,
                        language=lang,
                        model_name=model_name,
                        oom_fallback=oom_fallback,
                        allow_empty=_sample_allows_empty(sample),
                    )
                )
                result.metadata["model_used"] = model_used
                if fell_back:
                    result.metadata["oom_fell_back"] = True
                    oom_fallbacks += 1
                result.pipeline_ok = ok
                result.transcript_preview = _preview_text(pipeline_transcript or "")
                _assert_transcript_contract(
                    pipeline_transcript,
                    sample,
                    diarization=diarization,
                    allow_empty=_sample_allows_empty(sample),
                )
                result.ok = True
                pipeline_ok_count += 1
                pred = _run_sentiment_on_text(pipeline_transcript or "", device=device)
                result.sentiment_pred = pred
                sentiment_pairs.append((sample.expected_sentiment, pred))
            else:
                result.ok = True
        except Exception as exc:
            result.ok = False
            result.error = str(exc)
            errors.append(f"{sample.relative_path}: {exc}")
            logger.exception("Audio benchmark failed for %s", sample.relative_path)

        file_results.append(result)

    duration = time.time() - start
    summary: dict[str, Any] = {
        "n_success": sum(1 for f in file_results if f.ok),
        "n_failed": sum(1 for f in file_results if not f.ok),
    }
    if scenario in {"smoke", "asr", "sentiment_chain", "language_sanity"}:
        summary["asr_success_rate"] = round(asr_ok / len(samples), 4) if samples else 0.0
        if oom_fallbacks:
            summary["oom_fallbacks"] = oom_fallbacks
    if scenario == "pipeline":
        summary["pipeline_success_rate"] = (
            round(pipeline_ok_count / len(samples), 4) if samples else 0.0
        )
        if oom_fallbacks:
            summary["oom_fallbacks"] = oom_fallbacks

    comparable = [(exp, pred) for exp, pred in sentiment_pairs if exp and pred]
    if comparable:
        correct = sum(1 for exp, pred in comparable if exp == pred)
        summary["sentiment_accuracy"] = round(correct / len(comparable), 4)
        summary["sentiment_compared"] = len(comparable)

    return AudioRunReport(
        timestamp=datetime.now(UTC).isoformat(),
        scenario=scenario,
        packs=active_pack_ids,
        n_files=len(samples),
        duration_s=round(duration, 3),
        dry_run=False,
        device=device,
        backend=backend,
        files=file_results,
        summary=summary,
        errors=errors,
    )


def run_compare(
    *,
    providers: list[str],
    audio_root: str | None = None,
    pack_ids: list[str] | None = None,
    tags: list[str] | None = None,
    emotions: list[str] | None = None,
    actors: list[str] | None = None,
    limit: int | None = None,
    subset: str | None = None,
    device: str = "cpu",
    backend: str = "faster",
    language: str | None = None,
    dry_run: bool = False,
) -> AudioCompareReport:
    from ..transcription.router import AsrRouter, resolve_asr_provider

    resolved_providers = [resolve_asr_provider(provider) for provider in providers]
    catalog = load_catalog(audio_root)
    samples = resolve_samples(
        catalog,
        "smoke",
        pack_ids=pack_ids,
        tags=tags,
        emotions=emotions,
        actors=actors,
        limit=limit,
        subset=subset,
    )
    active_pack_ids = sorted({s.pack_id for s in samples})
    start = time.time()
    results: list[CompareFileResult] = []
    errors: list[str] = []

    if not samples:
        errors.append("No audio samples matched the selection.")
        return AudioCompareReport(
            timestamp=datetime.now(UTC).isoformat(),
            providers=resolved_providers,
            packs=active_pack_ids,
            n_files=0,
            n_runs=0,
            duration_s=0.0,
            dry_run=dry_run,
            device=device,
            backend=backend,
            results=[],
            summary={"error": "no_samples"},
            errors=errors,
        )

    if dry_run:
        for provider in resolved_providers:
            for sample in samples:
                results.append(
                    CompareFileResult(
                        provider=provider,
                        path=sample.path,
                        relative_path=sample.relative_path,
                        pack_id=sample.pack_id,
                        ok=True,
                    )
                )
        duration = time.time() - start
        return AudioCompareReport(
            timestamp=datetime.now(UTC).isoformat(),
            providers=resolved_providers,
            packs=active_pack_ids,
            n_files=len(samples),
            n_runs=len(results),
            duration_s=round(duration, 3),
            dry_run=True,
            device=device,
            backend=backend,
            results=results,
            summary={
                "dry_run": True,
                "providers": resolved_providers,
                "selected_files": len(samples),
                "planned_runs": len(results),
            },
            errors=errors,
        )

    router = AsrRouter()
    for provider in resolved_providers:
        for sample in samples:
            pack = catalog.active_packs().get(sample.pack_id)
            lang = language or (pack.default_asr_language if pack else sample.language)
            row = CompareFileResult(
                provider=provider,
                path=sample.path,
                relative_path=sample.relative_path,
                pack_id=sample.pack_id,
            )
            try:
                wall_start = time.time()
                transcript = router.transcribe(
                    sample.path,
                    provider=provider,
                    backend=backend,
                    device=device,
                    language=lang,
                )
                latency = time.time() - wall_start
                text = _transcript_text(transcript)
                reference = _reference_transcript(sample)
                row.latency_s = round(latency, 3)
                row.n_segments = len(getattr(transcript, "segments", None) or [])
                if reference and text:
                    row.wer = _word_error_rate(reference, text)
                row.estimated_cost_usd = _estimate_cloud_cost_usd(
                    getattr(transcript, "duration", None),
                    provider,
                )
                row.ok = bool(text.strip())
            except Exception as exc:
                row.ok = False
                row.error = str(exc)
                errors.append(f"{provider}:{sample.relative_path}: {exc}")
                logger.exception(
                    "Audio compare failed for %s via %s", sample.relative_path, provider
                )
            results.append(row)

    duration = time.time() - start
    by_provider: dict[str, dict[str, Any]] = {}
    for provider in resolved_providers:
        provider_rows = [row for row in results if row.provider == provider]
        successes = [row for row in provider_rows if row.ok]
        wers = [row.wer for row in successes if row.wer is not None]
        latencies = [row.latency_s for row in successes if row.latency_s is not None]
        costs = [row.estimated_cost_usd for row in successes if row.estimated_cost_usd is not None]
        by_provider[provider] = {
            "n_success": len(successes),
            "n_failed": len(provider_rows) - len(successes),
            "mean_wer": round(sum(wers) / len(wers), 4) if wers else None,
            "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "estimated_cost_usd": round(sum(costs), 6) if costs else None,
        }

    return AudioCompareReport(
        timestamp=datetime.now(UTC).isoformat(),
        providers=resolved_providers,
        packs=active_pack_ids,
        n_files=len(samples),
        n_runs=len(results),
        duration_s=round(duration, 3),
        dry_run=False,
        device=device,
        backend=backend,
        results=results,
        summary={"by_provider": by_provider},
        errors=errors,
    )


def _cuda_peak_reset_and_enabled(device: str) -> bool:
    """Reset CUDA peak memory stats when tracking GPU execution on an active CUDA device."""
    dev = str(device or "").strip().lower()
    if not (dev.startswith("cuda") or dev == "auto"):
        return False
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return True
    except Exception:
        return False
    return False


def _read_cuda_peak_mb(enabled: bool) -> float | None:
    """Read CUDA peak allocated VRAM in MiB when tracking is active."""
    if not enabled:
        return None
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        return None


def _run_pipeline_hypothesis(
    call: Any,
    *,
    asr_provider: str = "local",
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    diarization_backend: str = "heuristic",
    device: str = "cpu",
    language: str = "sv",
    profile: str = "callcenter",
    preprocess_mode: str = "callcenter",
    num_speakers: int | None = None,
    unload_asr_before_diarize: bool = False,
) -> Any:
    """Run local pipeline/abstain preset on a single ReferenceCall, capturing memory/latency."""
    import gc
    import tracemalloc

    from ..pipeline import CallAnalysisPipeline
    from ..transcription.base import add_diarization
    from ..transcription.factory import clear_transcriber_cache
    from ..transcription.router import AsrRouter
    from .diarization_eval import (
        CallHypothesis,
        diarization_error_rate,
        hypothesis_words_from_segments,
    )

    diar_norm = str(diarization_backend or "heuristic").strip().lower().replace("-", "_")
    if asr_provider != "local" or diar_norm not in {
        "heuristic",
        "pyannote",
        "sherpa_onnx",
        "abstain",
    }:
        raise ValueError(
            "Expected local ASR and heuristic, pyannote, sherpa_onnx or abstain diarization"
        )
    if not call.audio_path:
        return CallHypothesis(
            call_id=call.call_id,
            ok=False,
            error="missing_audio_path",
            audio_duration_s=call.audio_duration_s,
        )

    _require_cuda_if_requested(device)
    started = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    gpu_tracking = _cuda_peak_reset_and_enabled(device)
    try:
        # Select the engine explicitly. Auto-selection by HF_TOKEN would make
        # differently named benchmark presets run the same backend.
        transcript = AsrRouter().transcribe(
            call.audio_path,
            provider="local",
            backend=asr_backend,
            model_name=asr_model,
            device=device,
            language=language,
            diarize=False,
            preprocess_mode=preprocess_mode,
            word_timestamps=True,
        )
        if not any(seg.text.strip() for seg in transcript.segments):
            raise ValueError("empty_asr")
        if unload_asr_before_diarize:
            clear_transcriber_cache()
            gc.collect()
            if gpu_tracking:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if diar_norm != "abstain":
            transcript = add_diarization(
                transcript,
                call.audio_path,
                True,
                num_speakers,
                diarization_backend=diar_norm,
                device=device,
            )
            diar_info = transcript.diarization or {}
            if diar_info.get("backend") != diar_norm:
                reason = diar_info.get("reason") or diar_info.get("error") or "unavailable"
                raise RuntimeError(f"diarization_backend_unavailable:{reason}")
        segments = [seg.to_dict() for seg in transcript.segments]
        if diar_norm == "abstain":
            for segment in segments:
                segment.update(speaker="UNKNOWN", speaker_confidence=0.0, speaker_source="abstain")
                for word in segment.get("words", []):
                    word["speaker"] = "UNKNOWN"
        pipeline = CallAnalysisPipeline(device=device, profile=profile)
        pipeline.llm_blocked = True
        report = pipeline.analyze_segments(segments)
        role_map = report.results.get("role", {}).get("roles", {})
        words = hypothesis_words_from_segments(report.segments, role_map=role_map)
        qa_res = (report.results or {}).get("qa")
        _, peak_bytes = tracemalloc.get_traced_memory()
        return CallHypothesis(
            call_id=call.call_id,
            ok=True,
            words=words,
            qa_result=qa_res if isinstance(qa_res, dict) else None,
            der=diarization_error_rate(
                call.turns, (transcript.diarization or {}).get("segments", [])
            ),
            latency_s=round(time.perf_counter() - started, 4),
            audio_duration_s=call.audio_duration_s,
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 3),
            peak_gpu_memory_mb=_read_cuda_peak_mb(gpu_tracking),
        )
    except Exception as exc:
        logger.warning("Diarization eval failed (%s)", type(exc).__name__)
        _, peak_bytes = tracemalloc.get_traced_memory()
        return CallHypothesis(
            call_id=call.call_id,
            ok=False,
            error=type(exc).__name__,
            latency_s=round(time.perf_counter() - started, 4),
            audio_duration_s=call.audio_duration_s,
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 3),
            peak_gpu_memory_mb=_read_cuda_peak_mb(gpu_tracking),
        )
    finally:
        if not was_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()


def evaluate_diarization_calls(
    calls: list[Any],
    *,
    run_id: str = "frozen_local_kb_whisper",
    asr_provider: str = "local",
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    diarization_backend: str = "heuristic",
    device: str = "cpu",
    language: str = "sv",
    profile: str = "callcenter",
    preprocess_mode: str = "callcenter",
    num_speakers: int | None = None,
    unload_asr_before_diarize: bool = False,
    cold_start: bool = False,
    collar_s: float = 1.0,
    hypothesis_fn: Any | None = None,
) -> Any:
    """Evaluate a frozen or candidate diarization configuration across ReferenceCalls."""
    from .diarization_eval import evaluate_hypotheses

    hypotheses = []
    for call in calls:
        if hypothesis_fn is not None:
            try:
                hyp = hypothesis_fn(call)
            except Exception as exc:
                from .diarization_eval import CallHypothesis

                hyp = CallHypothesis(
                    call_id=call.call_id,
                    ok=False,
                    error=type(exc).__name__,
                    audio_duration_s=call.audio_duration_s,
                )
        else:
            hyp = _run_pipeline_hypothesis(
                call,
                asr_provider=asr_provider,
                asr_backend=asr_backend,
                asr_model=asr_model,
                diarization_backend=diarization_backend,
                device=device,
                language=language,
                profile=profile,
                preprocess_mode=preprocess_mode,
                num_speakers=num_speakers,
                unload_asr_before_diarize=unload_asr_before_diarize,
            )
        hypotheses.append(hyp)

    return evaluate_hypotheses(
        calls,
        hypotheses,
        run_id=run_id,
        preset=diarization_backend,
        cold_start=cold_start,
        collar_s=collar_s,
    )


def compare_diarization_baselines(
    calls: list[Any],
    *,
    baseline_config: dict[str, Any] | None = None,
    candidate_config: dict[str, Any] | None = None,
    device: str = "cpu",
    language: str = "sv",
    num_speakers: int | None = None,
    speed_only: bool = False,
    collar_s: float = 1.0,
    baseline_fn: Any | None = None,
    candidate_fn: Any | None = None,
    production: bool = False,
) -> Any:
    """Run paired baseline vs. candidate evaluation and enforce the P1 decision rule.

    With ``production=True`` (AUD-04) acceptance additionally requires every
    reference call to be human-verified, locked, and in the test split;
    machine-generated drafts can never production-approve.
    """
    from .diarization_eval import (
        ABSTAIN_REFERENCE_BASELINE,
        FROZEN_LOCAL_BASELINE,
        compare_diarization_runs,
    )

    base_cfg = dict(FROZEN_LOCAL_BASELINE)
    if baseline_config:
        base_cfg.update(baseline_config)
    cand_cfg = dict(ABSTAIN_REFERENCE_BASELINE)
    if candidate_config:
        cand_cfg.update(candidate_config)

    baseline_run = evaluate_diarization_calls(
        calls,
        run_id=str(base_cfg.get("name", "baseline")),
        asr_provider=str(base_cfg.get("asr_provider", "local")),
        asr_backend=str(base_cfg.get("asr_backend", "faster")),
        asr_model=str(base_cfg.get("asr_model", "kb-whisper-large")),
        diarization_backend=str(base_cfg.get("diarization_backend", "heuristic")),
        device=device,
        language=language,
        num_speakers=base_cfg.get("num_speakers", num_speakers),
        unload_asr_before_diarize=bool(base_cfg.get("unload_asr_before_diarize", False)),
        collar_s=collar_s,
        hypothesis_fn=baseline_fn,
    )
    candidate_run = evaluate_diarization_calls(
        calls,
        run_id=str(cand_cfg.get("name", "candidate")),
        asr_provider=str(cand_cfg.get("asr_provider", "local")),
        asr_backend=str(cand_cfg.get("asr_backend", "faster")),
        asr_model=str(cand_cfg.get("asr_model", "kb-whisper-large")),
        diarization_backend=str(cand_cfg.get("diarization_backend", "abstain")),
        device=device,
        language=language,
        num_speakers=cand_cfg.get("num_speakers", num_speakers),
        unload_asr_before_diarize=bool(cand_cfg.get("unload_asr_before_diarize", False)),
        collar_s=collar_s,
        hypothesis_fn=candidate_fn,
    )
    report = compare_diarization_runs(
        baseline_run,
        candidate_run,
        speed_only=speed_only,
        require_test_split=production,
    )
    if production:
        extra: list[str] = []
        if any(getattr(c, "annotation_status", "draft") != "human_verified" for c in calls):
            extra.append("reference_not_human_verified")
        if any(not getattr(c, "locked", False) for c in calls):
            extra.append("reference_not_locked")
        if extra:
            report = report.model_copy(
                update={
                    "accepted": False,
                    "rejection_reasons": [*report.rejection_reasons, *extra],
                }
            )
    return report


def _inspect_audio_format(path: str) -> dict[str, Any]:
    """Read basic WAV header metadata without opening audio payloads in logs."""
    import wave

    info: dict[str, Any] = {"channels": None, "sample_rate": None, "duration_s": None}
    try:
        with wave.open(path, "rb") as wf:
            rate = int(wf.getframerate())
            channels = int(wf.getnchannels())
            frames = int(wf.getnframes())
            info["channels"] = channels
            info["sample_rate"] = rate
            info["duration_s"] = round(frames / rate, 3) if rate > 0 else None
    except Exception:
        pass
    if info["duration_s"] is None:
        from ..diarization import DiarizationPipeline

        dur = DiarizationPipeline._get_audio_duration(path)
        info["duration_s"] = round(dur, 3) if dur > 0 else None
    return info


def probe_diarization_audio(
    audio_paths: list[str],
    *,
    backends: list[str] | None = None,
    num_speakers_modes: list[int | None] | None = None,
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    device: str = "cuda",
    language: str = "sv",
    profile: str = "callcenter",
    preprocess_mode: str = "callcenter",
    cold_start: bool = True,
) -> dict[str, Any]:
    """Probe mono/multi-backend diarization candidates on local audio (privacy-safe, zero text).

    Runs local ASR once per audio file so every diarization backend and speaker-count
    mode receives identical ASR segments and word timestamps.
    """
    import copy
    import tracemalloc
    from pathlib import Path

    from ..core.turns import speaker_role
    from ..diarization import clear_diarization_cache
    from ..pipeline import CallAnalysisPipeline
    from ..transcription.base import add_diarization
    from ..transcription.router import AsrRouter

    selected_backends = [
        str(b).strip().lower().replace("-", "_")
        for b in (backends or ["heuristic", "sherpa_onnx", "pyannote"])
        if str(b).strip()
    ]
    modes = num_speakers_modes if num_speakers_modes is not None else [None, 2]
    _require_cuda_if_requested(device)
    if cold_start:
        clear_diarization_cache()

    warmed_configs: set[tuple[str, int | None]] = set()
    rows: list[dict[str, Any]] = []
    router = AsrRouter()

    for audio_path in audio_paths:
        fmt = _inspect_audio_format(audio_path)
        file_name = Path(audio_path).name
        asr_started = time.perf_counter()
        asr_error: str | None = None
        base_transcript = None
        asr_gpu_track = _cuda_peak_reset_and_enabled(device)
        try:
            base_transcript = router.transcribe(
                audio_path,
                provider="local",
                backend=asr_backend,
                model_name=asr_model,
                device=device,
                language=language,
                diarize=False,
                preprocess_mode=preprocess_mode,
                word_timestamps=True,
            )
            if not any(seg.text.strip() for seg in base_transcript.segments):
                asr_error = "empty_asr"
        except Exception as exc:
            asr_error = type(exc).__name__
        asr_latency_s = round(time.perf_counter() - asr_started, 3)
        asr_gpu_mb = _read_cuda_peak_mb(asr_gpu_track)

        dur = fmt["duration_s"] or getattr(base_transcript, "duration", None)
        if fmt["duration_s"] is None and isinstance(dur, int | float) and dur > 0:
            fmt["duration_s"] = round(float(dur), 3)

        for backend_norm in selected_backends:
            effective_modes: list[int | None] = (
                [None] if backend_norm == "heuristic" else list(modes)
            )
            for n_sp in effective_modes:
                if base_transcript is None or asr_error is not None:
                    rows.append(
                        {
                            "file": file_name,
                            **fmt,
                            "backend_requested": backend_norm,
                            "backend_actual": None,
                            "ok": False,
                            "error": asr_error or "asr_failed",
                            "reason": asr_error,
                            "num_speakers_requested": n_sp,
                            "speakers_detected": 0,
                            "diar_segments": 0,
                            "asr_segments": 0,
                            "asr_words": 0,
                            "assigned_segments": 0,
                            "unknown_segments": 0,
                            "assigned_segment_ratio": 0.0,
                            "unknown_segment_ratio": 0.0,
                            "overlap_segments": 0,
                            "roles_summary": {"agent": 0, "customer": 0, "unknown": 0},
                            "qa_status": "not_evaluable",
                            "qa_score": None,
                            "qa_passed": None,
                            "word_turn_count": 0,
                            "assigned_words": 0,
                            "unknown_words": 0,
                            "assigned_word_ratio": 0.0,
                            "unknown_word_ratio": 0.0,
                            "overlap_words": 0,
                            "missing_timestamp_words": 0,
                            "source_segment_count_preserved": True,
                            "asr_latency_s": asr_latency_s,
                            "asr_peak_gpu_mb": asr_gpu_mb,
                            "diar_latency_s": None,
                            "diar_rtf": None,
                            "peak_python_mb": None,
                            "peak_gpu_mb": None,
                            "cold_start": False,
                        }
                    )
                    continue

                is_cold = (backend_norm, n_sp) not in warmed_configs
                warmed_configs.add((backend_norm, n_sp))

                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                diar_gpu_track = _cuda_peak_reset_and_enabled(device)
                t0 = time.perf_counter()
                try:
                    tx_copy = copy.deepcopy(base_transcript)
                    diared = add_diarization(
                        tx_copy,
                        audio_path,
                        True,
                        n_sp,
                        diarization_backend=backend_norm,
                        device=device,
                    )
                    diar_latency_s = round(time.perf_counter() - t0, 4)
                    diar_info = diared.diarization or {}
                    backend_actual = diar_info.get("backend")
                    diar_reason = diar_info.get("reason")
                    diar_error = diar_info.get("error")
                    ok = backend_actual == backend_norm

                    seg_dicts = [s.to_dict() for s in diared.segments]
                    assigned = sum(
                        1
                        for s in seg_dicts
                        if str(s.get("speaker") or "").strip().upper() not in {"", "UNKNOWN"}
                    )
                    total_segs = len(seg_dicts)
                    unknown_segs = total_segs - assigned
                    overlap_segs = sum(1 for s in seg_dicts if s.get("overlap"))
                    total_words = sum(len(s.get("words") or []) for s in seg_dicts)

                    pipeline = CallAnalysisPipeline(device=device, profile=profile)
                    pipeline.llm_blocked = True
                    report = pipeline.analyze_segments(seg_dicts)
                    role_map = report.results.get("role", {}).get("roles", {})
                    role_counts = {"agent": 0, "customer": 0, "unknown": 0}
                    for rseg in report.segments:
                        r = speaker_role(rseg.get("speaker"), role_map)
                        role_counts[r if r in role_counts else "unknown"] += 1
                    qa_res = (report.results or {}).get("qa") or {}
                    wt = (report.results or {}).get("word_turns") or {}
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_gpu_mb = _read_cuda_peak_mb(diar_gpu_track)
                    row_dur = fmt["duration_s"]
                    rows.append(
                        {
                            "file": file_name,
                            **fmt,
                            "backend_requested": backend_norm,
                            "backend_actual": backend_actual,
                            "ok": ok,
                            "error": None
                            if ok
                            else (diar_reason or diar_error or "backend_mismatch"),
                            "reason": diar_reason,
                            "num_speakers_requested": n_sp,
                            "speakers_detected": int(diar_info.get("num_speakers") or 0),
                            "diar_segments": len(diar_info.get("segments") or []),
                            "asr_segments": total_segs,
                            "asr_words": total_words,
                            "assigned_segments": assigned,
                            "unknown_segments": unknown_segs,
                            "assigned_segment_ratio": round(assigned / total_segs, 3)
                            if total_segs
                            else 0.0,
                            "unknown_segment_ratio": round(unknown_segs / total_segs, 3)
                            if total_segs
                            else 0.0,
                            "overlap_segments": overlap_segs,
                            "roles_summary": role_counts,
                            "qa_status": qa_res.get("status"),
                            "qa_score": qa_res.get("overall_qa_score"),
                            "qa_passed": qa_res.get("passed"),
                            "word_turn_count": int(wt.get("turn_count") or 0),
                            "assigned_words": int(wt.get("assigned_word_count") or 0),
                            "unknown_words": int(wt.get("unknown_word_count") or 0),
                            "assigned_word_ratio": float(wt.get("assigned_word_ratio") or 0.0),
                            "unknown_word_ratio": float(wt.get("unknown_word_ratio") or 0.0),
                            "overlap_words": int(wt.get("overlap_word_count") or 0),
                            "missing_timestamp_words": int(
                                wt.get("missing_timestamp_word_count") or 0
                            ),
                            "source_segment_count_preserved": (
                                wt.get("source_segment_count") == total_segs
                                and len(report.segments) == total_segs
                            ),
                            "asr_latency_s": asr_latency_s,
                            "asr_peak_gpu_mb": asr_gpu_mb,
                            "diar_latency_s": diar_latency_s,
                            "diar_rtf": round(diar_latency_s / row_dur, 4)
                            if isinstance(row_dur, int | float) and row_dur > 0
                            else None,
                            "peak_python_mb": round(peak_bytes / (1024 * 1024), 3),
                            "peak_gpu_mb": peak_gpu_mb,
                            "cold_start": is_cold,
                        }
                    )
                except Exception as exc:
                    diar_latency_s = round(time.perf_counter() - t0, 4)
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    rows.append(
                        {
                            "file": file_name,
                            **fmt,
                            "backend_requested": backend_norm,
                            "backend_actual": None,
                            "ok": False,
                            "error": type(exc).__name__,
                            "reason": str(exc)[:120],
                            "num_speakers_requested": n_sp,
                            "speakers_detected": 0,
                            "diar_segments": 0,
                            "asr_segments": len(base_transcript.segments),
                            "asr_words": 0,
                            "assigned_segments": 0,
                            "unknown_segments": len(base_transcript.segments),
                            "assigned_segment_ratio": 0.0,
                            "unknown_segment_ratio": 1.0 if base_transcript.segments else 0.0,
                            "overlap_segments": 0,
                            "roles_summary": {"agent": 0, "customer": 0, "unknown": 0},
                            "qa_status": "not_evaluable",
                            "qa_score": None,
                            "qa_passed": None,
                            "word_turn_count": 0,
                            "assigned_words": 0,
                            "unknown_words": 0,
                            "assigned_word_ratio": 0.0,
                            "unknown_word_ratio": 0.0,
                            "overlap_words": 0,
                            "missing_timestamp_words": 0,
                            "source_segment_count_preserved": True,
                            "asr_latency_s": asr_latency_s,
                            "asr_peak_gpu_mb": asr_gpu_mb,
                            "diar_latency_s": diar_latency_s,
                            "diar_rtf": None,
                            "peak_python_mb": round(peak_bytes / (1024 * 1024), 3),
                            "peak_gpu_mb": _read_cuda_peak_mb(diar_gpu_track),
                            "cold_start": is_cold,
                        }
                    )
                finally:
                    if not was_tracing and tracemalloc.is_tracing():
                        tracemalloc.stop()

    summary: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        mode_tag = (
            "auto" if row["num_speakers_requested"] is None else str(row["num_speakers_requested"])
        )
        key = f"{row['backend_requested']}:{mode_tag}"
        grouped.setdefault(key, []).append(row)

    for key, group in grouped.items():
        ok_rows = [r for r in group if r["ok"]]
        cold_lats = [
            r["diar_latency_s"]
            for r in group
            if r["cold_start"] and r["diar_latency_s"] is not None
        ]
        warm_lats = [
            r["diar_latency_s"]
            for r in group
            if not r["cold_start"] and r["diar_latency_s"] is not None
        ]
        rtfs = [r["diar_rtf"] for r in ok_rows if r["diar_rtf"] is not None]
        py_mems = [r["peak_python_mb"] for r in group if r["peak_python_mb"] is not None]
        gpu_mems = [r["peak_gpu_mb"] for r in group if r["peak_gpu_mb"] is not None]
        assigned_ratios = [r["assigned_segment_ratio"] for r in ok_rows]
        unknown_ratios = [r["unknown_segment_ratio"] for r in ok_rows]
        assigned_word_ratios = [r["assigned_word_ratio"] for r in ok_rows]
        unknown_word_ratios = [r["unknown_word_ratio"] for r in ok_rows]
        word_turns_list = [r["word_turn_count"] for r in ok_rows]
        errors = sorted({str(r["error"]) for r in group if not r["ok"] and r.get("error")})
        summary[key] = {
            "n_files": len(group),
            "n_ok": len(ok_rows),
            "n_failed": len(group) - len(ok_rows),
            "errors": errors,
            "cold_latency_s": round(cold_lats[0], 4) if cold_lats else None,
            "warm_mean_latency_s": round(sum(warm_lats) / len(warm_lats), 4) if warm_lats else None,
            "mean_diar_rtf": round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
            "max_python_mb": round(max(py_mems), 2) if py_mems else None,
            "max_gpu_mb": round(max(gpu_mems), 2) if gpu_mems else None,
            "mean_assigned_ratio": round(sum(assigned_ratios) / len(assigned_ratios), 3)
            if assigned_ratios
            else None,
            "mean_unknown_ratio": round(sum(unknown_ratios) / len(unknown_ratios), 3)
            if unknown_ratios
            else None,
            "mean_assigned_word_ratio": round(
                sum(assigned_word_ratios) / len(assigned_word_ratios), 3
            )
            if assigned_word_ratios
            else None,
            "mean_unknown_word_ratio": round(sum(unknown_word_ratios) / len(unknown_word_ratios), 3)
            if unknown_word_ratios
            else None,
            "total_overlap_words": sum(int(r.get("overlap_words") or 0) for r in ok_rows),
            "total_missing_ts_words": sum(
                int(r.get("missing_timestamp_words") or 0) for r in ok_rows
            ),
            "mean_word_turns": round(sum(word_turns_list) / len(word_turns_list), 2)
            if word_turns_list
            else None,
            "qa_evaluable_calls": sum(
                1 for r in ok_rows if r.get("qa_status") in {"passed", "failed"}
            ),
        }

    return {
        "schema": "diarization_probe_v1",
        "timestamp": datetime.now(UTC).isoformat(),
        "asr_backend": asr_backend,
        "asr_model": asr_model,
        "device": device,
        "language": language,
        "profile": profile,
        "preprocess_mode": preprocess_mode,
        "n_files": len(audio_paths),
        "backends": selected_backends,
        "summary": summary,
        "rows": rows,
    }


def run_diarization_shadow_batch(
    audio_paths: list[str],
    *,
    candidate_backend: str = "sherpa_onnx",
    candidate_num_speakers: int | None = 2,
    primary_backend: str = "heuristic",
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    device: str = "cuda",
    language: str = "sv",
    profile: str = "callcenter",
    preprocess_mode: str = "callcenter",
    shadow_store_dir: str | None = None,
) -> dict[str, Any]:
    """Run privacy-safe P6 shadow comparison (single local ASR pass per recording)."""
    import copy
    from pathlib import Path
    from types import SimpleNamespace

    from ..diarization_shadow import (
        ShadowDiarizationConfig,
        ShadowDiffStore,
        resolve_effective_diarization_decision,
        run_local_deterministic_eval,
        run_shadow_comparison,
    )
    from ..transcription.base import add_diarization
    from ..transcription.router import AsrRouter

    _require_cuda_if_requested(device)
    cfg = ShadowDiarizationConfig(
        mode="shadow",
        primary_backend=primary_backend,
        candidate_backend=candidate_backend,
        candidate_num_speakers=candidate_num_speakers,
        store_dir=shadow_store_dir or "",
    )
    store = ShadowDiffStore(store_dir=cfg.store_dir or None)
    router = AsrRouter()
    rows: list[dict[str, Any]] = []

    for audio_path in audio_paths:
        base_tx = router.transcribe(
            audio_path,
            provider="local",
            backend=asr_backend,
            model_name=asr_model,
            device=device,
            language=language,
            diarize=False,
            preprocess_mode=preprocess_mode,
            word_timestamps=True,
        )
        decision = resolve_effective_diarization_decision(
            audio_path,
            config=cfg,
            asr_backend=asr_backend,
            asr_model=asr_model,
            explicit_num_speakers=None,
        )
        primary_tx = add_diarization(
            copy.deepcopy(base_tx),
            audio_path,
            True,
            None,
            diarization_backend=decision.primary_backend,
            device=device,
        )
        primary_segs, primary_results = run_local_deterministic_eval(
            diared_transcript=primary_tx,
            profile=profile,
            qa_scorecard="standard_support_v1",
            device=device,
        )
        primary_report = SimpleNamespace(
            diarization=primary_tx.diarization,
            segments=primary_segs,
            results=primary_results,
        )
        diff_record = run_shadow_comparison(
            audio_path=audio_path,
            primary_transcript=base_tx,
            primary_report=primary_report,
            decision=decision,
            profile=profile,
            qa_scorecard="standard_support_v1",
            device=device,
            store=store,
            call_ref=Path(audio_path).name,
        )
        rows.append(diff_record)

    return {
        "schema": "diarization_shadow_batch_v1",
        "timestamp": datetime.now(UTC).isoformat(),
        "asr_backend": asr_backend,
        "asr_model": asr_model,
        "device": device,
        "language": language,
        "profile": profile,
        "preprocess_mode": preprocess_mode,
        "primary_backend": cfg.primary_backend,
        "candidate_backend": cfg.candidate_backend,
        "candidate_num_speakers": cfg.candidate_num_speakers,
        "n_files": len(audio_paths),
        "shadow_store_dir": str(store.root_dir),
        "summary": store.summarize(),
        "rows": rows,
    }


def _validate_r08_draft_output_path(output_path: Path, *, allow_tracked_path: bool) -> Path:
    """Enforce that draft ReferenceCall YAML files stay outside tracked repo directories."""
    out_resolved = output_path.resolve()
    if allow_tracked_path:
        return out_resolved
    repo_root = Path(__file__).resolve().parent.parent.parent
    try:
        rel = out_resolved.relative_to(repo_root)
    except ValueError:
        return out_resolved

    allowed_root = Path("data") / "import"
    if (rel == allowed_root or rel.is_relative_to(allowed_root)) and rel.name != ".gitkeep":
        return out_resolved
    raise ValueError(
        f"Refusing to write draft reference YAML inside tracked repo path '{out_resolved}'. "
        "Use 'data/import/' or a path outside the repository (or pass allow_tracked_path=True)."
    )


def build_reference_call_skeletons(
    audio_paths: list[str],
    *,
    output_path: str | Path,
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    diarization_backend: str = "sherpa_onnx",
    num_speakers: int | None = 2,
    device: str = "cuda",
    language: str = "sv",
    preprocess_mode: str = "callcenter",
    split: str = "dev",
    allow_tracked_path: bool = False,
) -> Path:
    """Generate an unreviewed R08 ReferenceCall YAML draft outside Git from local audio."""
    import hashlib
    from pathlib import Path

    import yaml

    from ..analysis.role_classifier import infer_roles
    from ..core.word_turns import build_word_turns
    from ..transcription.router import AsrRouter
    from .diarization_eval import ReferenceCall, ReferenceTurn

    if split not in {"dev", "test"}:
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")

    out_resolved = _validate_r08_draft_output_path(
        Path(output_path),
        allow_tracked_path=allow_tracked_path,
    )
    _require_cuda_if_requested(device)
    router = AsrRouter()
    calls_dump: list[dict[str, Any]] = []

    for audio_path in audio_paths:
        src_path = Path(audio_path)
        tx = router.transcribe(
            audio_path,
            provider="local",
            backend=asr_backend,
            model_name=asr_model,
            device=device,
            language=language,
            diarize=True,
            num_speakers=num_speakers,
            diarization_backend=diarization_backend,
            preprocess_mode=preprocess_mode,
            word_timestamps=True,
        )
        seg_dicts = [s.to_dict() for s in (tx.segments or [])]
        role_map = infer_roles(seg_dicts)
        wt = build_word_turns(seg_dicts, role_map=role_map if isinstance(role_map, dict) else None)

        turns: list[dict[str, Any]] = []
        for idx, turn in enumerate(wt.get("turns") or [], start=1):
            raw_role = str(turn.get("role") or "unknown").strip().lower()
            mapped_role: Literal["agent", "customer", "other"] = (
                "agent"
                if raw_role == "agent"
                else ("customer" if raw_role == "customer" else "other")
            )
            start_s = float(turn.get("start") if turn.get("start") is not None else 0.0)
            end_s = float(turn.get("end") if turn.get("end") is not None else start_s)
            if end_s < start_s:
                end_s = start_s
            turns.append(
                ReferenceTurn(
                    turn_id=f"t{idx}",
                    speaker=str(turn.get("speaker") or "UNKNOWN"),
                    start=round(start_s, 3),
                    end=round(end_s, 3),
                    role=mapped_role,
                    text=str(turn.get("text") or "").strip(),
                    overlap=bool(turn.get("overlap")),
                    handover=False,
                    critical_words=[],
                    ambiguous=(mapped_role == "other"),
                ).model_dump(mode="json")
            )

        call_hash = hashlib.sha256(src_path.name.encode("utf-8")).hexdigest()[:8]
        call_id = f"{src_path.stem}_{call_hash}"
        dur = (
            float(tx.duration) if isinstance(tx.duration, int | float) and tx.duration > 0 else None
        )
        ref_call = ReferenceCall(
            call_id=call_id,
            recording_type="mono",
            split=split,  # type: ignore[arg-type]
            audio_path=str(src_path.resolve()),
            audio_duration_s=round(dur, 3) if dur is not None else None,
            turns=[ReferenceTurn.model_validate(t) for t in turns],
        )
        calls_dump.append(ref_call.model_dump(mode="json"))

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# DRAFT R08 ReferenceCall annotations — manual human review required before running diarize-eval; "
        "DO NOT COMMIT\n"
    )
    body = yaml.safe_dump({"calls": calls_dump}, sort_keys=False, allow_unicode=True)
    out_resolved.write_text(header + body, encoding="utf-8")
    return out_resolved
