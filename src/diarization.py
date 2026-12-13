"""Speaker diarization for Swedish call center conversations.

Supports three backends:
    - 'pyannote': pyannote.audio (requires HF token + gated model access)
    - 'sherpa_onnx': offline ONNX diarization (pyannote segmentation + 3D-Speaker CAM++, no token)
    - 'heuristic': energy/VAD speech activity without speaker attribution (UNKNOWN)

Usage:
    from src.diarization import DiarizationPipeline
    dp = DiarizationPipeline()
    segments = dp.diarize("audio.wav", num_speakers=2)
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time
import wave
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports for optional backends
_HAS_PYANNOTE = False
try:
    from pyannote.audio import Pipeline as PyannotePipeline

    _HAS_PYANNOTE = True
except ImportError:
    PyannotePipeline = None  # type: ignore

_HAS_WHISPERX = False
try:
    import whisperx  # type: ignore # noqa: F401

    _HAS_WHISPERX = True
except ImportError:
    pass

_HAS_SHERPA_ONNX = False
try:
    import sherpa_onnx  # type: ignore

    _HAS_SHERPA_ONNX = True
except ImportError:
    sherpa_onnx = None  # type: ignore

# Process-local engine cache to avoid reloading weights per call while allowing clean resets.
_ENGINE_CACHE: dict[tuple[Any, ...], Any] = {}


def clear_diarization_cache() -> None:
    """Release cached acoustic diarization engines and reclaim host/GPU memory."""
    _ENGINE_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _normalize_backend_name(backend: str | None) -> str:
    """Normalize diarization backend identifiers consistently."""
    if not backend:
        return "heuristic"
    return str(backend).strip().lower().replace("-", "_")


def _classify_pyannote_error(exc: BaseException) -> str:
    """Map pyannote initialization errors to machine-readable fallback codes."""
    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()
    if (
        "403" in msg
        or "gated" in msg
        or "gated" in exc_name
        or "access denied" in msg
        or "restricted" in msg
    ):
        return "gated_repo_403"
    if (
        "out of memory" in msg
        or "cudaerrormemoryallocation" in msg
        or ("cuda" in msg and "memory" in msg)
    ):
        return "cuda_oom"
    return "init_failed"


@dataclass
class SpeakerSegment:
    """A diarized segment with speaker label and timing."""

    start: float
    end: float
    speaker: str
    confidence: float = 1.0
    source: str | None = None
    reason: str | None = None


@dataclass
class DiarizationResult:
    """Result of speaker diarization."""

    segments: list[SpeakerSegment] = field(default_factory=list)
    num_speakers: int = 0
    speakers: list[str] = field(default_factory=list)
    backend: str = "heuristic"
    processing_time_s: float = 0.0
    audio_duration_s: float | None = None
    speaker_assigned: bool = True
    reason: str | None = None

    def speaker_timeline(self, speaker: str) -> list[tuple[float, float]]:
        """Get time ranges where a specific speaker is active."""
        return [(s.start, s.end) for s in self.segments if s.speaker == speaker]

    def speaker_ratio(self, speaker: str) -> float:
        """Fraction of total audio spoken by a given speaker."""
        if not self.segments or self.audio_duration_s is None or self.audio_duration_s <= 0:
            return 0.0
        total = sum(s.end - s.start for s in self.segments if s.speaker == speaker)
        return total / self.audio_duration_s

    def to_dict(self) -> dict[str, Any]:
        seg_dicts: list[dict[str, Any]] = []
        for s in self.segments:
            item: dict[str, Any] = {
                "start": s.start,
                "end": s.end,
                "speaker": s.speaker,
                "confidence": s.confidence,
            }
            if s.source is not None:
                item["source"] = s.source
            if s.reason is not None:
                item["reason"] = s.reason
            seg_dicts.append(item)
        out: dict[str, Any] = {
            "segments": seg_dicts,
            "num_speakers": self.num_speakers,
            "speakers": self.speakers,
            "backend": self.backend,
            "processing_time_s": self.processing_time_s,
            "speaker_assigned": self.speaker_assigned,
        }
        if self.reason is not None:
            out["reason"] = self.reason
        return out


class DiarizationPipeline:
    """Speaker diarization pipeline with multiple backends.

    Args:
        backend: 'pyannote', 'sherpa_onnx', or 'heuristic' (default, VAD-only UNKNOWN).
        hf_token: HuggingFace token for pyannote models.
        device: 'cpu', 'cuda', or 'auto'.
        model_dir: Optional directory for local Sherpa-ONNX weights.
        clustering_threshold: Clustering threshold for Sherpa-ONNX (higher = fewer speakers).
        verify_checksums: Verify pinned SHA-256 checksums for local ONNX artifacts.
    """

    def __init__(
        self,
        backend: str = "heuristic",
        hf_token: str | None = None,
        device: str = "cpu",
        model_dir: str | Path | None = None,
        clustering_threshold: float = 0.5,
        verify_checksums: bool = True,
    ) -> None:
        normalized = _normalize_backend_name(backend)
        self.requested_backend = normalized
        self.backend = normalized
        self.device = device
        self.hf_token = (
            hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or ""
        )
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.clustering_threshold = float(clustering_threshold)
        self.verify_checksums = verify_checksums
        self.init_error: str | None = None
        self._pipeline: Any = None
        self._sherpa_paths: Any = None

        if self.backend == "pyannote":
            self._init_pyannote()
        elif self.backend == "sherpa_onnx":
            self._init_sherpa_onnx()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def diarize(
        self,
        audio_path: str,
        num_speakers: int | None = 2,
        min_segment_length: float | None = None,
    ) -> DiarizationResult:
        """Run speaker diarization on an audio file.

        Args:
            audio_path: Path to audio file.
            num_speakers: Expected number of speakers (None = auto-detect).
            min_segment_length: Minimum segment duration in seconds (default: 0.2 for
                acoustic diarizers to preserve short replies, 1.0 for VAD heuristic).

        Returns:
            DiarizationResult with speaker-labelled segments.
        """
        t0 = time.time()
        effective_min_len = (
            float(min_segment_length)
            if min_segment_length is not None
            else (0.2 if self.backend in {"pyannote", "sherpa_onnx"} else 1.0)
        )

        if self.backend == "pyannote" and self._pipeline is not None:
            result = self._diarize_pyannote(audio_path, num_speakers, effective_min_len)
        elif self.backend == "sherpa_onnx" and self._sherpa_paths is not None:
            result = self._diarize_sherpa_onnx(audio_path, num_speakers, effective_min_len)
        else:
            result = self._diarize_heuristic(audio_path, num_speakers, effective_min_len)

        result.processing_time_s = round(time.time() - t0, 2)
        return result

    def assign_speakers_to_segments(
        self,
        asr_segments: list[dict[str, Any]],
        diarization: DiarizationResult,
    ) -> list[dict[str, Any]]:
        """Assign speaker labels to ASR transcript segments.

        For each ASR segment, finds the dominant speaker based on temporal overlap
        with diarization segments. Never guesses a speaker from VAD-only segments.

        Args:
            asr_segments: List of ASR segments with 'start' and 'end' keys.
            diarization: DiarizationResult from diarize().

        Returns:
            ASR segments with added 'speaker', 'speaker_confidence', 'speaker_source',
            'speaker_reason', 'overlap', and optional 'overlap_speakers' keys.
        """
        from .core.word_turns import assign_speakers_to_word_dicts

        if not diarization.segments:
            for seg in asr_segments:
                seg["speaker"] = "UNKNOWN"
                seg["speaker_confidence"] = 0.0
                seg["speaker_source"] = diarization.backend
                seg["speaker_reason"] = diarization.reason or "empty_diarization"
                seg["overlap"] = False
            assign_speakers_to_word_dicts(
                asr_segments,
                diarization.segments,
                backend=diarization.backend,
                speaker_assigned=diarization.speaker_assigned,
                reason=diarization.reason,
            )
            return asr_segments

        for asr_seg in asr_segments:
            a_start = float(asr_seg.get("start", 0) or 0)
            end = asr_seg.get("end")
            a_end = float(end) if end is not None else a_start + 1

            # Find overlapping diarization segments (ignore unassigned UNKNOWN segments).
            speaker_votes: dict[str, float] = {}
            asr_seg.pop("overlap_speakers", None)
            intervals: list[tuple[float, float, str]] = []
            unknown_overlap = 0.0
            for ds in diarization.segments:
                overlap = min(a_end, ds.end) - max(a_start, ds.start)
                if overlap > 0:
                    if ds.speaker and ds.speaker.strip().upper() != "UNKNOWN":
                        intervals.append((max(a_start, ds.start), min(a_end, ds.end), ds.speaker))
                        speaker_votes[ds.speaker] = speaker_votes.get(ds.speaker, 0.0) + overlap
                    else:
                        unknown_overlap += overlap

            # Adjacent speakers within one ASR segment are not simultaneous.
            active_until: dict[str, float] = {}
            simultaneous: set[str] = set()
            for start, end_time, label in sorted(intervals):
                for other, until in active_until.items():
                    if other != label and until > start:
                        simultaneous.update((other, label))
                active_until[label] = max(active_until.get(label, end_time), end_time)
            active_speakers = sorted(simultaneous)
            has_overlap = len(active_speakers) > 1

            if speaker_votes:
                dominant = max(speaker_votes.items(), key=lambda kv: kv[1])
                if (
                    sum(math.isclose(v, dominant[1], abs_tol=1e-9) for v in speaker_votes.values())
                    > 1
                ):
                    asr_seg["speaker"] = "UNKNOWN"
                    asr_seg["speaker_confidence"] = 0.0
                    asr_seg["speaker_source"] = diarization.backend
                    asr_seg["speaker_reason"] = "equal_overlap"
                    asr_seg["overlap"] = has_overlap
                    if has_overlap:
                        asr_seg["overlap_speakers"] = active_speakers
                    continue
                total = sum(speaker_votes.values()) + unknown_overlap
                asr_seg["speaker"] = dominant[0]
                asr_seg["speaker_confidence"] = round(dominant[1] / total, 3) if total > 0 else 0.0
                asr_seg["speaker_source"] = diarization.backend
                asr_seg["speaker_reason"] = (
                    "dominant_overlap_with_crosstalk" if has_overlap else "dominant_overlap"
                )
                asr_seg["overlap"] = has_overlap
                if has_overlap:
                    asr_seg["overlap_speakers"] = active_speakers
            elif (
                not diarization.speaker_assigned
                or diarization.backend == "heuristic"
                or unknown_overlap > 0
            ):
                asr_seg["speaker"] = "UNKNOWN"
                asr_seg["speaker_confidence"] = 0.0
                asr_seg["speaker_source"] = "vad_unassigned"
                asr_seg["speaker_reason"] = diarization.reason or "no_acoustic_diarization"
                asr_seg["overlap"] = False
            else:
                asr_seg["speaker"] = "UNKNOWN"
                asr_seg["speaker_confidence"] = 0.0
                asr_seg["speaker_source"] = diarization.backend
                asr_seg["speaker_reason"] = "no_diarization_overlap"
                asr_seg["overlap"] = False

        assign_speakers_to_word_dicts(
            asr_segments,
            diarization.segments,
            backend=diarization.backend,
            speaker_assigned=diarization.speaker_assigned,
            reason=diarization.reason,
        )
        return asr_segments

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------
    def _init_pyannote(self) -> None:
        """Initialize pyannote pipeline cleanly and record structured failure reasons."""
        if not _HAS_PYANNOTE or PyannotePipeline is None:
            logger.warning("pyannote.audio not installed. Falling back to heuristic.")
            self.init_error = "pyannote_not_installed"
            self.backend = "heuristic"
            return

        if not self.hf_token:
            logger.warning(
                "No HF_TOKEN provided. pyannote requires authentication. Falling back to heuristic."
            )
            self.init_error = "missing_hf_token"
            self.backend = "heuristic"
            return

        with suppress(Exception):
            from .install.asr_assets import (
                ensure_speechbrain_windows_compat,
                ensure_torch_load_weights_compat,
                ensure_torchaudio_audiometadata,
            )

            ensure_torchaudio_audiometadata()
            ensure_torch_load_weights_compat()
            ensure_speechbrain_windows_compat()

        target_device = "cpu"
        if _normalize_backend_name(self.device) != "cpu":
            try:
                from .core.device import whisperx_torch_device

                target_device = whisperx_torch_device(self.device)
            except Exception:
                target_device = "cpu"

        cache_key = (
            "pyannote",
            "pyannote/speaker-diarization-3.1",
            target_device,
            id(PyannotePipeline),
        )
        cached = _ENGINE_CACHE.get(cache_key)
        if cached is not None:
            self._pipeline = cached
            return

        try:
            pipeline = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
            if pipeline is None:
                raise RuntimeError("PyannotePipeline.from_pretrained returned None")
            if target_device != "cpu":
                import torch

                if torch.cuda.is_available() and target_device.startswith("cuda"):
                    pipeline.to(torch.device(target_device))
            _ENGINE_CACHE[cache_key] = pipeline
            self._pipeline = pipeline
            logger.info("pyannote diarization pipeline initialized | device=%s", target_device)
        except Exception as exc:
            self.init_error = _classify_pyannote_error(exc)
            logger.warning(
                "Failed to initialize pyannote (%s): %s. Falling back to heuristic.",
                self.init_error,
                exc,
            )
            self._pipeline = None
            self.backend = "heuristic"

    def _diarize_pyannote(
        self,
        audio_path: str,
        num_speakers: int | None,
        min_segment_length: float,
    ) -> DiarizationResult:
        """Run pyannote diarization."""
        call_kwargs: dict[str, Any] = (
            {"num_speakers": int(num_speakers)}
            if num_speakers is not None
            else {"min_speakers": 1, "max_speakers": 10}
        )
        try:
            diarization = self._pipeline(audio_path, **call_kwargs)
        except Exception as path_exc:
            if not Path(audio_path).is_file():
                raise
            audio_np = self._load_audio_numpy(audio_path)
            if audio_np is None or len(audio_np) == 0:
                raise path_exc
            import torch

            waveform = torch.from_numpy(audio_np).unsqueeze(0)
            diarization = self._pipeline(
                {"waveform": waveform, "sample_rate": 16000}, **call_kwargs
            )

        segments: list[SpeakerSegment] = []
        speakers_set: set[str] = set()

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration < min_segment_length:
                continue
            raw_sp = str(speaker).strip()
            speaker_label = raw_sp if raw_sp.upper().startswith("SPEAKER_") else f"SPEAKER_{raw_sp}"
            segments.append(
                SpeakerSegment(
                    start=round(turn.start, 3),
                    end=round(turn.end, 3),
                    speaker=speaker_label,
                    confidence=1.0,
                    source="pyannote",
                    reason="acoustic_diarization",
                )
            )
            speakers_set.add(speaker_label)

        return DiarizationResult(
            segments=segments,
            num_speakers=len(speakers_set),
            speakers=sorted(speakers_set),
            backend="pyannote",
            speaker_assigned=bool(segments),
            reason=None if segments else "empty_diarization",
        )

    def _init_sherpa_onnx(self) -> None:
        """Verify local Sherpa-ONNX package and pinned offline ONNX weights."""
        if not _HAS_SHERPA_ONNX or sherpa_onnx is None:
            logger.warning("sherpa-onnx not installed. Falling back to heuristic.")
            self.init_error = "sherpa_onnx_not_installed"
            self.backend = "heuristic"
            return

        try:
            from .install.diarization_assets import resolve_sherpa_diarization_paths

            self._sherpa_paths = resolve_sherpa_diarization_paths(
                self.model_dir,
                verify_checksums=self.verify_checksums,
            )
        except FileNotFoundError as exc:
            logger.warning(
                "Sherpa-ONNX diarization weights missing (%s). Falling back to heuristic.", exc
            )
            self.init_error = "missing_diarization_weights"
            self.backend = "heuristic"
        except ValueError as exc:
            logger.warning(
                "Sherpa-ONNX diarization checksum check failed (%s). Falling back to heuristic.",
                exc,
            )
            self.init_error = "checksum_mismatch"
            self.backend = "heuristic"
        except Exception as exc:
            logger.warning(
                "Failed to initialize Sherpa-ONNX diarization (%s). Falling back to heuristic.",
                exc,
            )
            self.init_error = "init_failed"
            self.backend = "heuristic"

    def _get_sherpa_engine(
        self,
        *,
        num_speakers: int | None,
        min_duration_on: float,
        min_duration_off: float,
    ) -> Any:
        """Create or retrieve cached Sherpa-ONNX OfflineSpeakerDiarization instance."""
        assert sherpa_onnx is not None
        assert self._sherpa_paths is not None

        num_clusters = int(num_speakers) if num_speakers is not None else -1
        # Keep ONNX diarization on CPU to avoid dual-model GPU VRAM contention on 12 GB cards.
        provider = "cpu"
        num_threads = max(1, min(4, os.cpu_count() or 2))
        seg_path = str(self._sherpa_paths.segmentation_model)
        emb_path = str(self._sherpa_paths.embedding_model)

        cache_key = (
            "sherpa_onnx",
            seg_path,
            emb_path,
            provider,
            num_threads,
            num_clusters,
            round(self.clustering_threshold, 4),
            round(min_duration_on, 3),
            round(min_duration_off, 3),
            id(sherpa_onnx.OfflineSpeakerDiarization),
        )
        cached = _ENGINE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        seg_cfg = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg_path),
            num_threads=num_threads,
            debug=False,
            provider=provider,
        )
        emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=emb_path,
            num_threads=num_threads,
            debug=False,
            provider=provider,
        )
        cluster_cfg = sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters,
            threshold=float(self.clustering_threshold),
            compute_confidence=True,
        )
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=seg_cfg,
            embedding=emb_cfg,
            clustering=cluster_cfg,
            min_duration_on=float(min_duration_on),
            min_duration_off=float(min_duration_off),
        )
        if hasattr(config, "validate") and not config.validate():
            raise ValueError("invalid_sherpa_config")

        engine = sherpa_onnx.OfflineSpeakerDiarization(config)
        _ENGINE_CACHE[cache_key] = engine
        logger.info(
            "Sherpa-ONNX diarization initialized | num_clusters=%d | threshold=%.2f | threads=%d",
            num_clusters,
            self.clustering_threshold,
            num_threads,
        )
        return engine

    def _diarize_sherpa_onnx(
        self,
        audio_path: str,
        num_speakers: int | None,
        min_segment_length: float,
    ) -> DiarizationResult:
        """Run offline Sherpa-ONNX speaker diarization on 16 kHz mono audio."""
        try:
            audio_dur = self._get_audio_duration(audio_path)
        except Exception as exc:
            logger.debug("Could not read audio duration for Sherpa-ONNX diarization: %s", exc)
            audio_dur = None

        audio_np = self._load_audio_numpy(audio_path)
        if audio_np is None or len(audio_np) == 0:
            return DiarizationResult(
                segments=[],
                num_speakers=0,
                speakers=[],
                backend="sherpa_onnx",
                audio_duration_s=audio_dur,
                speaker_assigned=False,
                reason="audio_load_failed",
            )

        min_on = max(0.1, float(min_segment_length))
        engine = self._get_sherpa_engine(
            num_speakers=num_speakers,
            min_duration_on=min_on,
            min_duration_off=0.5,
        )
        raw_result = engine.process(audio_np)
        raw_segments = (
            raw_result.sort_by_start_time()
            if hasattr(raw_result, "sort_by_start_time")
            else list(raw_result)
        )

        segments: list[SpeakerSegment] = []
        speakers_set: set[str] = set()
        for seg in raw_segments:
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", 0.0))
            if end - start < min_segment_length:
                continue
            raw_sp = getattr(seg, "speaker", 0)
            if isinstance(raw_sp, int) or str(raw_sp).isdigit():
                speaker_label = f"SPEAKER_{int(raw_sp):02d}"
            else:
                raw_text = str(raw_sp).strip()
                speaker_label = (
                    raw_text if raw_text.upper().startswith("SPEAKER_") else f"SPEAKER_{raw_text}"
                )
            raw_conf = getattr(seg, "confidence", None)
            conf = (
                round(float(raw_conf), 3)
                if isinstance(raw_conf, (int, float)) and 0.0 < float(raw_conf) <= 1.0
                else 1.0
            )
            segments.append(
                SpeakerSegment(
                    start=round(start, 3),
                    end=round(end, 3),
                    speaker=speaker_label,
                    confidence=conf,
                    source="sherpa_onnx",
                    reason="acoustic_diarization",
                )
            )
            speakers_set.add(speaker_label)

        resolved_dur = (
            audio_dur
            if (audio_dur is not None and audio_dur > 0)
            else round(len(audio_np) / 16000.0, 3)
        )
        return DiarizationResult(
            segments=segments,
            num_speakers=len(speakers_set),
            speakers=sorted(speakers_set),
            backend="sherpa_onnx",
            audio_duration_s=resolved_dur,
            speaker_assigned=bool(segments),
            reason=None if segments else "empty_diarization",
        )

    def _diarize_heuristic(
        self,
        audio_path: str,
        num_speakers: int | None,
        min_segment_length: float,
    ) -> DiarizationResult:
        """VAD-only speech activity segmentation when no acoustic diarizer is available.

        Preserves speech timelines for downstream diagnostics while assigning
        ``speaker="UNKNOWN"`` instead of alternating speakers across pauses.
        """
        del num_speakers  # unused: VAD-only path never invents speakers
        fallback_reason = self.init_error or "no_acoustic_diarization"
        try:
            audio_dur = self._get_audio_duration(audio_path)
        except Exception as exc:
            logger.debug("Could not read audio duration for heuristic diarization: %s", exc)
            audio_dur = None

        # Try to use VAD segments if faster-whisper is available
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            audio_np = self._load_audio_numpy(audio_path)
            if audio_np is not None and len(audio_np) > 0:
                timestamps = get_speech_timestamps(
                    audio_np,
                    VadOptions(
                        threshold=0.5,
                        min_speech_duration_ms=int(min_segment_length * 1000),
                        min_silence_duration_ms=500,
                    ),
                )
                segments: list[SpeakerSegment] = []
                for ts in timestamps:
                    start = ts["start"] / 16000.0
                    end = ts["end"] / 16000.0
                    if end - start >= min_segment_length:
                        segments.append(
                            SpeakerSegment(
                                start=round(start, 3),
                                end=round(end, 3),
                                speaker="UNKNOWN",
                                confidence=0.0,
                                source="vad_unassigned",
                                reason=fallback_reason,
                            )
                        )
                return DiarizationResult(
                    segments=segments,
                    num_speakers=0,
                    speakers=[],
                    backend="heuristic",
                    audio_duration_s=audio_dur,
                    speaker_assigned=False,
                    reason=fallback_reason,
                )
        except Exception as e:
            logger.debug("faster-whisper VAD failed: %s. Trying energy-based VAD.", e)

        # Fallback 2: energy-based VAD using numpy
        audio_np = self._load_audio_numpy(audio_path)
        if audio_np is not None and len(audio_np) > 0:
            energy_segments = self._energy_vad(audio_np, min_segment_length)
            if energy_segments:
                vad_segments: list[SpeakerSegment] = []
                for start, end in energy_segments:
                    if end - start >= min_segment_length:
                        vad_segments.append(
                            SpeakerSegment(
                                start=round(start, 3),
                                end=round(end, 3),
                                speaker="UNKNOWN",
                                confidence=0.0,
                                source="vad_unassigned",
                                reason=fallback_reason,
                            )
                        )
                if vad_segments:
                    return DiarizationResult(
                        segments=vad_segments,
                        num_speakers=0,
                        speakers=[],
                        backend="heuristic",
                        audio_duration_s=audio_dur or len(audio_np) / 16000.0,
                        speaker_assigned=False,
                        reason=fallback_reason,
                    )

        # Duration alone provides no evidence of speech.
        return DiarizationResult(
            segments=[],
            num_speakers=0,
            speakers=[],
            backend="heuristic",
            audio_duration_s=audio_dur,
            speaker_assigned=False,
            reason=fallback_reason,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _get_audio_duration(path: str) -> float:
        """Get audio duration in seconds via ffprobe with pure-Python WAV fallback."""
        try:
            import subprocess

            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except Exception as e:
            logger.debug("ffprobe duration lookup failed for %s: %s", path, e)

        try:
            with wave.open(path, "rb") as wf:
                rate = wf.getframerate()
                return float(wf.getnframes()) / float(rate) if rate > 0 else 0.0
        except Exception as e:
            logger.warning("Failed to get audio duration for %s: %s", path, e)
            return 0.0

    @staticmethod
    def _load_audio_numpy(path: str) -> np.ndarray | None:
        """Load audio as 16 kHz mono float32 numpy array (ffmpeg with WAV fallback)."""
        import subprocess
        import tempfile

        tmp_path: str | None = None
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)  # noqa: SIM115
            tmp_path = tmp.name
            tmp.close()  # Close immediately to avoid Windows lock issues

            subprocess.run(
                ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", "-f", "wav", tmp_path],
                capture_output=True,
                timeout=30,
                check=True,
            )
            with wave.open(tmp_path, "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as e:
            logger.debug("ffmpeg audio decode failed for %s (%s); trying wave fallback", path, e)
        finally:
            if tmp_path:
                with suppress(OSError):
                    os.unlink(tmp_path)  # Windows may still hold the file briefly

        return DiarizationPipeline._load_wav_fallback(path)

    @staticmethod
    def _load_wav_fallback(path: str) -> np.ndarray | None:
        """Pure-Python PCM WAV loader + resampler to 16 kHz mono float32."""
        try:
            with wave.open(path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                frames = wf.readframes(n_frames)

            if n_frames <= 0 or sample_rate <= 0:
                return None

            if sampwidth == 2:
                audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sampwidth == 1:
                audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                logger.warning("Unsupported WAV sample width %d in %s", sampwidth, path)
                return None

            if n_channels > 1:
                usable = (len(audio) // n_channels) * n_channels
                audio = audio[:usable].reshape(-1, n_channels).mean(axis=1)

            if sample_rate != 16000 and len(audio) > 0:
                try:
                    from scipy.signal import resample_poly

                    divisor = math.gcd(16000, int(sample_rate))
                    up = 16000 // divisor
                    down = int(sample_rate) // divisor
                    audio = resample_poly(audio, up, down).astype(np.float32)
                except Exception:
                    target_len = max(1, int(round(len(audio) * 16000.0 / float(sample_rate))))
                    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                    audio = np.interp(x_new, x_old, audio).astype(np.float32)

            return np.asarray(audio, dtype=np.float32)
        except Exception as e:
            logger.warning("Failed to load audio as numpy from %s: %s", path, e)
            return None

    @staticmethod
    def _energy_vad(
        audio: np.ndarray,
        min_segment_length: float,
        frame_duration_ms: float = 30.0,
        energy_threshold_db: float = -40.0,
        min_silence_ms: float = 300.0,
    ) -> list[tuple[float, float]]:
        """Simple energy-based voice activity detection.

        Divides audio into frames, computes RMS energy, and detects
        speech segments above a relative energy threshold.

        Args:
            audio: 1D numpy array of audio samples (16kHz, mono).
            min_segment_length: Minimum segment duration in seconds.
            frame_duration_ms: Frame size in milliseconds.
            energy_threshold_db: Energy threshold relative to max in dB.
            min_silence_ms: Minimum silence to split segments in ms.

        Returns:
            List of (start_s, end_s) speech segments.
        """
        if len(audio) == 0:
            return []

        sr = 16000
        frame_len = int(sr * frame_duration_ms / 1000)
        if frame_len == 0:
            return []

        # Compute RMS energy per frame
        n_frames = len(audio) // frame_len
        energies: list[float] = []
        for i in range(n_frames):
            frame = audio[i * frame_len : (i + 1) * frame_len]
            rms = np.sqrt(np.mean(frame**2))
            # Convert to dB, clamp at -60 dB floor
            db = 20.0 * np.log10(max(rms, 1e-6))
            energies.append(db)

        if not energies:
            return []

        # Dynamic threshold: max energy minus threshold offset
        max_energy = max(energies)
        threshold = max_energy + energy_threshold_db  # e.g. -40 dB below peak

        # Binary speech detection
        is_speech = [e > threshold for e in energies]

        # Merge short gaps and split on long silence
        min_silence_frames = max(1, int(min_silence_ms / frame_duration_ms))
        min_speech_frames = max(1, int(min_segment_length * 1000 / frame_duration_ms))

        # Merge: require at least min_silence_frames of non-speech to split
        merged_speech = list(is_speech)
        for _ in range(2):  # Two passes of morphological smoothing
            for i in range(1, len(merged_speech) - 1):
                if not merged_speech[i]:
                    # If surrounded by speech on both sides within short gap, fill
                    left_speech = any(merged_speech[max(0, i - min_silence_frames) : i])
                    right_speech = any(
                        merged_speech[i + 1 : min(len(merged_speech), i + 1 + min_silence_frames)]
                    )
                    if left_speech and right_speech:
                        merged_speech[i] = True

        # Extract segments
        segments: list[tuple[float, float]] = []
        in_speech = False
        seg_start = 0

        for i, speech in enumerate(merged_speech):
            if speech and not in_speech:
                seg_start = i
                in_speech = True
            elif not speech and in_speech:
                # Check if segment is long enough
                duration_frames = i - seg_start
                if duration_frames >= min_speech_frames:
                    start_s = seg_start * frame_duration_ms / 1000.0
                    end_s = i * frame_duration_ms / 1000.0
                    segments.append((start_s, end_s))
                in_speech = False

        # Close final segment
        if in_speech:
            duration_frames = len(merged_speech) - seg_start
            if duration_frames >= min_speech_frames:
                start_s = seg_start * frame_duration_ms / 1000.0
                end_s = len(merged_speech) * frame_duration_ms / 1000.0
                segments.append((start_s, end_s))

        return segments


__all__ = [
    "DiarizationPipeline",
    "DiarizationResult",
    "SpeakerSegment",
    "clear_diarization_cache",
]
