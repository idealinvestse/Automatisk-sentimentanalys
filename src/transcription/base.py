"""Base definitions and protocols for ASR transcribers."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import Any, Protocol

from ..core.models import Segment, Transcript

logger = logging.getLogger(__name__)

_MODEL_ALIASES = {
    "kb-whisper-large": "KBLab/kb-whisper-large",
    "kb-whisper-medium": "KBLab/kb-whisper-medium",
    "large-v3": "openai/whisper-large-v3",
}


def resolve_model_name(name: str) -> str:
    """Resolve a model alias or return the name as-is."""
    if not name:
        return _MODEL_ALIASES["kb-whisper-large"]
    key = name.strip()
    return _MODEL_ALIASES.get(key, key)


def resolve_model_name_for_backend(name: str, backend: str = "faster") -> str:
    """Resolve a model name for a specific ASR backend.

    faster-whisper and whisperx require CTranslate2-compatible checkpoints
    (e.g. bare ``large-v3``), while transformers expects HuggingFace repo ids.
    """
    canonical = resolve_model_name(name)
    b = (backend or "faster").lower()
    if b not in ("faster", "whisperx"):
        return canonical

    lower = canonical.lower()
    if "kb-whisper" in lower or "kblab" in lower:
        return canonical

    if canonical.startswith("openai/"):
        candidate = canonical.split("/", 1)[1]
        if candidate.startswith("whisper-"):
            candidate = candidate[len("whisper-") :]
        return candidate

    return canonical


def format_hotwords_for_asr(hotwords: list[str] | str | None) -> str | None:
    """Normalize hotwords to the space-separated string faster-whisper expects."""
    if not hotwords:
        return None
    if isinstance(hotwords, str):
        text = hotwords.strip()
        return text or None
    words = [str(w).strip() for w in hotwords if str(w).strip()]
    return " ".join(words) if words else None


def _resolve_diarization_backend(diarization_backend: str | None) -> str:
    """Resolve diarization backend explicitly or pick pyannote when token is set; else heuristic."""
    if diarization_backend is not None:
        return str(diarization_backend).strip().lower().replace("-", "_")
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if token:
        from ..diarization import _HAS_PYANNOTE

        if _HAS_PYANNOTE:
            return "pyannote"
    return "heuristic"


def add_diarization(
    transcript: Transcript,
    audio_path: str,
    diarize: bool,
    num_speakers: int | None,
    diarization_backend: str | None = None,
    device: str | None = None,
    hf_token: str | None = None,
) -> Transcript:
    """Add speaker diarization to a Transcript object if requested.

    Returns a new Transcript; the input object is not mutated."""
    if not diarize:
        return transcript

    backend = _resolve_diarization_backend(diarization_backend)
    try:
        from ..diarization import DiarizationPipeline

        dp_kwargs: dict[str, Any] = {"backend": backend}
        if device is not None:
            dp_kwargs["device"] = device
        if hf_token is not None:
            dp_kwargs["hf_token"] = hf_token
        dp = DiarizationPipeline(**dp_kwargs)
        diar_result = dp.diarize(audio_path, num_speakers=num_speakers)

        # Convert transcript segments to dicts as expected by assign_speakers_to_segments
        segments_dict = [s.to_dict() for s in transcript.segments]
        assigned_dicts = dp.assign_speakers_to_segments(segments_dict, diar_result)

        # Re-convert assigned segment dicts to Segment objects
        updated_segments = [Segment.from_dict(s_dict) for s_dict in assigned_dicts]

        diar_payload = diar_result.to_dict()
        actual_backend = getattr(diar_result, "backend", None)
        if backend != "heuristic" and (
            actual_backend == "failed"
            or (
                actual_backend == "heuristic"
                and getattr(diar_result, "speaker_assigned", None) is False
            )
        ):
            diar_payload.setdefault("fallback_backend", "heuristic")
            diar_payload.setdefault("fallback_from", backend)

        logger.info(
            "Diarization added | speakers=%d | segments=%d",
            diar_result.num_speakers,
            len(updated_segments),
        )
        return replace(
            transcript,
            segments=updated_segments,
            diarization=diar_payload,
        )
    except Exception as e:
        logger.warning("Diarization failed: %s. Falling back safely to UNKNOWN.", e)
        from ..core.word_turns import assign_speakers_to_word_dicts

        fallback_dicts = [s.to_dict() for s in transcript.segments]
        for seg_dict in fallback_dicts:
            seg_dict["speaker"] = "UNKNOWN"
            seg_dict["speaker_confidence"] = 0.0
            seg_dict["speaker_source"] = "vad_unassigned"
            seg_dict["speaker_reason"] = "diarization_failed_fallback"
            seg_dict["overlap"] = False
            seg_dict.pop("overlap_speakers", None)
        assign_speakers_to_word_dicts(
            fallback_dicts,
            [],
            backend="failed",
            speaker_assigned=False,
            reason="diarization_failed_fallback",
        )
        updated_segments = [Segment.from_dict(s_dict) for s_dict in fallback_dicts]
        return replace(
            transcript,
            segments=updated_segments,
            diarization={
                "error": str(e),
                "backend": "failed",
                "fallback_backend": "heuristic",
                "fallback_from": backend,
                "speaker_assigned": False,
                "reason": "diarization_failed_fallback",
            },
        )


class Transcriber(Protocol):
    """Protocol defining the interface for transcription backends."""

    def transcribe(
        self,
        audio_path: str,
        language: str = "sv",
        beam_size: int = 5,
        vad: bool = True,
        word_timestamps: bool = True,
        chunk_length_s: int = 30,
        revision: str | None = None,
        diarize: bool = False,
        num_speakers: int | None = 2,
        hotwords: list[str] | None = None,
        initial_prompt: str | None = None,
        preprocess: bool = False,
        preprocess_mode: str | None = None,
        diarization_backend: str | None = None,
    ) -> Transcript:
        """Transcribe an audio file and return a Transcript object.

        Args:
            audio_path: Path to the audio file.
            language: Language code (e.g. 'sv').
            beam_size: Beam size for decoding.
            vad: Enable Voice Activity Detection (VAD) filter.
            word_timestamps: Return word-level timestamps if available.
            chunk_length_s: Chunk length in seconds.
            revision: Model revision or release variant.
            diarize: Enable speaker diarization.
            num_speakers: Expected number of speakers (None for auto).
            hotwords: Optional list of domain-specific words to boost (e.g. company terms,
                      "fakturering", "återbetalning"). Passed to Whisper for better WER on
                      callcenter vocabulary.
            initial_prompt: Optional text prompt to condition the decoder (helps with
                            style, names, expected terminology at the start of the call).
            preprocess: If True, run basic audio preprocessing (high-pass + noise
                        reduction if noisereduce installed) before ASR.
            preprocess_mode: Explicit mode: ``off``, ``basic``, or ``callcenter``.
                               ``callcenter`` enables v2 bandpass/normalize chain and
                               tuned VAD for Swedish telephone recordings. Overrides
                               ``preprocess`` when set.
        """
        ...
