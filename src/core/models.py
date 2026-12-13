"""Shared data models for the Automatic Sentiment Analysis system."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def _optional_finite_float(val: Any) -> float | None:
    """Parse finite float values while preserving ``None`` and rejecting NaN/inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


@dataclass
class Word:
    """Represents a single transcribed word with optional timestamp and speaker provenance."""

    start: float | None = None
    end: float | None = None
    word: str = ""
    prob: float = 0.0
    speaker: str | None = None
    speaker_confidence: float | None = None
    speaker_source: str | None = None
    speaker_reason: str | None = None
    overlap: bool | None = None
    overlap_speakers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        res: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "word": self.word,
            "prob": self.prob,
        }
        if self.speaker is not None:
            res["speaker"] = self.speaker
        if self.speaker_confidence is not None:
            res["speaker_confidence"] = self.speaker_confidence
        if self.speaker_source is not None:
            res["speaker_source"] = self.speaker_source
        if self.speaker_reason is not None:
            res["speaker_reason"] = self.speaker_reason
        if self.overlap is not None:
            res["overlap"] = self.overlap
        if self.overlap_speakers:
            res["overlap_speakers"] = list(self.overlap_speakers)
        return res

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Word:
        raw_prob = _optional_finite_float(data.get("prob"))
        raw_overlap = data.get("overlap")
        raw_overlap_speakers = data.get("overlap_speakers") or []
        return cls(
            start=_optional_finite_float(data.get("start")),
            end=_optional_finite_float(data.get("end")),
            word=str(data.get("word", "")),
            prob=raw_prob if raw_prob is not None else 0.0,
            speaker=data.get("speaker"),
            speaker_confidence=_optional_finite_float(data.get("speaker_confidence")),
            speaker_source=data.get("speaker_source"),
            speaker_reason=data.get("speaker_reason"),
            overlap=bool(raw_overlap) if raw_overlap is not None else None,
            overlap_speakers=[str(sp) for sp in raw_overlap_speakers if sp],
        )


@dataclass
class Segment:
    """Represents a segment of a conversation, with optional word-level details."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None
    avg_confidence: float | None = None
    # Task 1.2: explicit confidence + low_confidence flag for downstream
    # (e.g. higher lexicon weight on uncertain ASR segments). Stored both
    # at top level (for easy access) and in properties for forward compat.
    confidence: float | None = None
    low_confidence: bool = False
    properties: dict[str, Any] = field(default_factory=dict)
    # Speaker diarization support/provenance (kept strictly distinct from ASR confidence).
    speaker_confidence: float | None = None
    speaker_source: str | None = None
    speaker_reason: str | None = None
    overlap: bool | None = None
    overlap_speakers: list[str] = field(default_factory=list)
    # Role inference support/provenance.
    role_confidence: float | None = None
    role_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        res: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }
        if self.words:
            res["words"] = [w.to_dict() for w in self.words]
        if self.speaker is not None:
            res["speaker"] = self.speaker
        if self.avg_confidence is not None:
            res["avg_confidence"] = self.avg_confidence
        if self.confidence is not None:
            res["confidence"] = self.confidence
        if self.low_confidence:
            res["low_confidence"] = True
        if self.properties:
            res["properties"] = self.properties
        if self.speaker_confidence is not None:
            res["speaker_confidence"] = self.speaker_confidence
        if self.speaker_source is not None:
            res["speaker_source"] = self.speaker_source
        if self.speaker_reason is not None:
            res["speaker_reason"] = self.speaker_reason
        if self.overlap is not None:
            res["overlap"] = self.overlap
        if self.overlap_speakers:
            res["overlap_speakers"] = list(self.overlap_speakers)
        if self.role_confidence is not None:
            res["role_confidence"] = self.role_confidence
        if self.role_source is not None:
            res["role_source"] = self.role_source
        return res

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        words_data = data.get("words", [])
        words = [Word.from_dict(w) for w in words_data] if words_data else []
        raw_conf = data.get("confidence")
        confidence = raw_conf if raw_conf is not None else data.get("avg_confidence")
        raw_sp_conf = data.get("speaker_confidence")
        speaker_confidence = float(raw_sp_conf) if raw_sp_conf is not None else None
        raw_overlap = data.get("overlap")
        overlap = bool(raw_overlap) if raw_overlap is not None else None
        raw_overlap_speakers = data.get("overlap_speakers") or []
        overlap_speakers = [str(sp) for sp in raw_overlap_speakers if sp]
        raw_role_conf = data.get("role_confidence")
        role_confidence = float(raw_role_conf) if raw_role_conf is not None else None
        raw_props = data.get("properties")
        properties = dict(raw_props) if isinstance(raw_props, dict) else {}
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            text=str(data.get("text", "")),
            words=words,
            speaker=data.get("speaker"),
            avg_confidence=data.get("avg_confidence"),
            confidence=confidence,
            low_confidence=bool(data.get("low_confidence", False)),
            properties=properties,
            speaker_confidence=speaker_confidence,
            speaker_source=data.get("speaker_source"),
            speaker_reason=data.get("speaker_reason"),
            overlap=overlap,
            overlap_speakers=overlap_speakers,
            role_confidence=role_confidence,
            role_source=data.get("role_source"),
        )


@dataclass
class Transcript:
    """Represents the complete transcription output of an audio file."""

    model: str
    backend: str
    language: str
    duration: float | None
    processing_time: float
    segments: list[Segment] = field(default_factory=list)
    revision: str | None = None
    diarization: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    provider: str = "local"

    def to_dict(self) -> dict[str, Any]:
        res: dict[str, Any] = {
            "model": self.model,
            "backend": self.backend,
            "language": self.language,
            "duration": self.duration,
            "processing_time": self.processing_time,
            "segments": [s.to_dict() for s in self.segments],
            "provider": self.provider,
        }
        if self.revision:
            res["revision"] = self.revision
        if self.diarization:
            res["diarization"] = self.diarization
        if self.warnings:
            res["warnings"] = self.warnings
        return res

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        segs_data = data.get("segments", [])
        segments = [Segment.from_dict(s) for s in segs_data]
        return cls(
            model=str(data.get("model", "")),
            backend=str(data.get("backend", "")),
            language=str(data.get("language", "sv")),
            duration=data.get("duration"),
            processing_time=float(data.get("processing_time", 0.0)),
            segments=segments,
            revision=data.get("revision"),
            diarization=data.get("diarization"),
            warnings=list(data.get("warnings") or []),
            provider=str(data.get("provider", "local")),
        )


@dataclass
class AnalysisContext:
    """Context passed to all analyzers during pipeline execution."""

    transcript: Transcript | None = None
    segments: list[Segment] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)


@dataclass
class CallAnalysisReport:
    """Unified and backwards-compatible analysis report for a call.

    llm field (additive in Fas 3.2+): contains Mistral holistic output when deep analysis
    was enabled. Local results always remain the base in the other fields + results dict.
    """

    segments: list[dict[str, Any]] = field(default_factory=list)
    sentiment_results: list[dict[str, Any]] = field(default_factory=list)
    intent_results: list[tuple[str, float]] = field(default_factory=list)
    diarization: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    topics: dict[str, Any] = field(default_factory=dict)
    insights: dict[str, Any] = field(default_factory=dict)
    risks: dict[str, Any] = field(default_factory=dict)
    processing_time_s: float = 0.0
    results: dict[str, Any] = field(
        default_factory=dict
    )  # Stores arbitrary model outputs dynamically
    llm: dict[str, Any] = field(
        default_factory=dict
    )  # Mistral/OpenRouter holistic output (Fas 3.2+)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary, maintaining backward compatibility."""
        return {
            "segments": self.segments,
            "sentiment_results": self.sentiment_results,
            "intent_results": [
                {"intent": i, "confidence": round(c, 3)} for i, c in self.intent_results
            ],
            "diarization": self.diarization,
            "summary": self.summary,
            "topics": self.topics,
            "insights": self.insights,
            "risks": self.risks,
            "processing_time_s": self.processing_time_s,
            "results": self.results,
            "llm": self.llm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CallAnalysisReport:
        """Reconstruct a report from :meth:`to_dict` output (e.g. aggregate cache)."""
        raw_intent = data.get("intent_results") or []
        intent_results: list[tuple[str, float]] = []
        for item in raw_intent:
            if isinstance(item, dict):
                intent_results.append(
                    (str(item.get("intent", "")), float(item.get("confidence", 0.0)))
                )
            elif isinstance(item, list | tuple) and len(item) >= 2:
                intent_results.append((str(item[0]), float(item[1])))
        return cls(
            segments=list(data.get("segments") or []),
            sentiment_results=list(data.get("sentiment_results") or []),
            intent_results=intent_results,
            diarization=data.get("diarization"),
            summary=dict(data.get("summary") or {}),
            topics=dict(data.get("topics") or {}),
            insights=dict(data.get("insights") or {}),
            risks=dict(data.get("risks") or {}),
            processing_time_s=float(data.get("processing_time_s") or 0.0),
            results=dict(data.get("results") or {}),
            llm=dict(data.get("llm") or {}),
        )
