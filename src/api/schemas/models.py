"""Pydantic request and response models for the Swedish Sentiment API."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ...core.call_identity import (
    VERIFIED_ASSIGNMENT_SOURCES,
    intervals_have_reliable_boundaries,
    normalize_call_type,
    parse_aware_timestamp_utc,
    validate_agent_id,
)
from ..path_validation import (
    validate_audio_path,
    validate_batch_audio_input,
    validate_directory_path,
    validate_lexicon_path,
    validate_state_file_path,
)

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MAX_FAS4_CALLS = 50
MAX_SEGMENTS_PER_CALL = 200
MAX_ANALYSIS_JOB_SEGMENTS = 5000
MAX_ANALYSIS_JOB_TEXT_CHARS = 1_000_000
MAX_ANALYZE_TEXTS = 1000


class AsrParamsMixin(BaseModel):
    """Shared ASR parameters used across transcription-related endpoints."""

    model: str = Field("kb-whisper-large")
    backend: str = Field(
        "faster", description="faster | transformers | whisperx (alignment + diarization)"
    )
    device: str = Field("auto")
    language: str = Field("sv")
    beam_size: int = Field(5, ge=1, le=10)
    vad: bool = Field(True)
    chunk_length_s: int = Field(30, ge=5, le=60)
    revision: str | None = Field(None, description="KB-Whisper revision: standard|strict|subtitle")
    diarize: bool = Field(False, description="Run speaker diarization")
    num_speakers: int | None = Field(None, description="Expected number of speakers (None=auto)")
    hotwords: list[str] | None = Field(
        None, description="Domain-specific words to boost (callcenter terms etc.)"
    )
    initial_prompt: str | None = Field(None, description="Conditioning prompt for ASR decoder")
    provider: Literal["local", "cloud"] = Field(
        "local",
        description="ASR provider: local (default) | cloud (Deepgram, opt-in)",
    )
    cloud_fallback_local: bool = Field(
        False,
        description="Fall back to local ASR if cloud fails (default off)",
    )


# ---------------------------------------------------------------------------
# /analyze
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    texts: list[str] = Field(..., description="List of texts to analyze")
    datatype: str | None = Field(None, description="Data type: post, comment, article, review, ...")
    source: str | None = Field(None, description="Source: forum, magazine, news, social, ...")
    profile: str | None = Field(None, description="Explicit profile name to use")
    model: str | None = Field(None, description="Optional model override")
    device: str | None = Field("auto", description="Device: auto, cpu, cuda, cuda:0, mps")
    batch_size: int = Field(16, ge=1, le=128)
    return_all_scores: bool = Field(False)
    max_length: int | None = Field(None, ge=8, le=4096)
    clean: bool = Field(True)
    normalize: bool = Field(True)
    lexicon_file: str | None = Field(
        None,
        description="Path to Swedish lexicon (CSV/TSV) with columns term|word and polarity|score|sentiment",
    )
    lexicon_weight: float = Field(0.0, ge=0.0, le=1.0, description="Blend weight [0..1]")

    @field_validator("texts")
    @classmethod
    def texts_must_not_be_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("texts must not be empty")
        if len(v) > MAX_ANALYZE_TEXTS:
            raise ValueError(f"texts must not exceed {MAX_ANALYZE_TEXTS} items")
        return v

    @field_validator("lexicon_file")
    @classmethod
    def lexicon_file_must_be_allowed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_lexicon_path(v)


class AnalyzeResponse(BaseModel):
    meta: dict[str, Any]
    timestamp: str
    results: list[Any]


class AgentIntervalModel(BaseModel):
    """Attributed agent time interval within a call."""

    agent_id: str
    start_s: float | None = Field(None, ge=0.0)
    end_s: float | None = Field(None, ge=0.0)
    assignment_status: Literal["verified", "unverified"] = "unverified"
    assignment_source: Literal[
        "none",
        "operator_manual",
        "metadata_import",
        "cti_import",
        "filename_rule",
        "unverified_hint",
    ] = "operator_manual"
    boundaries_reliable: bool = True

    @field_validator("agent_id")
    @classmethod
    def _validate_interval_agent_id(cls, v: str) -> str:
        validated = validate_agent_id(v)
        if validated is None:
            raise ValueError("agent_id is required")
        return validated


class _CallAttributionInputMixin(BaseModel):
    """Optional server-controlled attribution, occurrence timestamp, and call type inputs."""

    agent_id: str | None = Field(None, description="Canonical agent identifier")
    assignment_status: (
        Literal["verified", "unverified", "unknown", "multi_agent_ambiguous"] | None
    ) = None
    assignment_source: (
        Literal[
            "none",
            "operator_manual",
            "metadata_import",
            "cti_import",
            "filename_rule",
            "unverified_hint",
        ]
        | None
    ) = None
    agent_intervals: list[AgentIntervalModel] | None = None
    occurred_at: str | None = Field(
        None, description="Timezone-aware ISO-8601 call occurrence timestamp"
    )
    call_type: str | None = Field(None, description="Comparable call/case type slug")

    @field_validator("agent_id")
    @classmethod
    def _validate_optional_agent_id(cls, v: str | None) -> str | None:
        return validate_agent_id(v)

    @field_validator("occurred_at")
    @classmethod
    def _validate_optional_occurred_at(cls, v: str | None) -> str | None:
        if v is None:
            return None
        parsed = parse_aware_timestamp_utc(v)
        assert parsed is not None
        return parsed.isoformat()

    @field_validator("call_type")
    @classmethod
    def _validate_optional_call_type(cls, v: str | None) -> str | None:
        return normalize_call_type(v)

    @model_validator(mode="after")
    def _validate_attribution_consistency(self) -> _CallAttributionInputMixin:
        intervals = self.agent_intervals or []
        distinct_agents = {iv.agent_id for iv in intervals}
        if (
            len(distinct_agents) == 1
            and self.agent_id is not None
            and self.agent_id not in distinct_agents
        ):
            raise ValueError("Top-level agent_id conflicts with agent_intervals")
        if self.assignment_status == "verified":
            if self.agent_id is None and not intervals:
                raise ValueError("Verified assignment requires agent_id or agent_intervals")
            if (
                self.assignment_source is not None
                and self.assignment_source not in VERIFIED_ASSIGNMENT_SOURCES
            ):
                raise ValueError(
                    f"Verified assignment requires a verified assignment_source, got {self.assignment_source!r}"
                )
        if (
            self.assignment_status == "verified"
            and len(distinct_agents) > 1
            and not intervals_have_reliable_boundaries([iv.model_dump() for iv in intervals])
        ):
            raise ValueError(
                "Multi-agent intervals without reliable non-overlapping boundaries cannot be verified"
            )
        return self


class CallAssignmentRequest(BaseModel):
    """Operator update payload for PATCH /calls/{call_id}/assignment."""

    agent_id: str | None = Field(None, description="Canonical agent identifier")
    assignment_status: Literal["verified", "unverified", "unknown", "multi_agent_ambiguous"] = (
        "verified"
    )
    assignment_source: Literal[
        "none",
        "operator_manual",
        "metadata_import",
        "cti_import",
        "filename_rule",
        "unverified_hint",
    ] = "operator_manual"
    agent_intervals: list[AgentIntervalModel] | None = None
    occurred_at: str | None = Field(
        None, description="Timezone-aware ISO-8601 call occurrence timestamp"
    )
    call_type: str | None = Field(None, description="Comparable call/case type slug")
    assigned_by: str = Field("operator", min_length=1, max_length=64)
    expected_revision: int | None = Field(None, ge=1)

    @field_validator("agent_id")
    @classmethod
    def _validate_assignment_agent_id(cls, v: str | None) -> str | None:
        return validate_agent_id(v)

    @field_validator("occurred_at")
    @classmethod
    def _validate_assignment_occurred_at(cls, v: str | None) -> str | None:
        if v is None:
            return None
        parsed = parse_aware_timestamp_utc(v)
        assert parsed is not None
        return parsed.isoformat()

    @field_validator("call_type")
    @classmethod
    def _validate_assignment_call_type(cls, v: str | None) -> str | None:
        return normalize_call_type(v)


# ---------------------------------------------------------------------------
# /transcribe
# ---------------------------------------------------------------------------


class TranscribeRequest(AsrParamsMixin, _CallAttributionInputMixin):
    audio_path: str = Field(..., description="Path to audio file accessible by the server")
    original_filename: str | None = Field(
        None,
        description="Original upload filename; used for customer identification when a customer registry is active",
    )
    word_timestamps: bool = Field(True)
    preprocess: bool = Field(False, description="Enable audio preprocessing before ASR")
    preprocess_mode: str | None = Field(
        None,
        description="Preprocess mode: off | basic | callcenter (v2 bandpass + tuned VAD). Overrides legacy boolean when set.",
    )
    run_partial_analysis: bool = Field(
        False,
        description="After ASR, run incremental partial pipeline on transcript segments (local path)",
    )

    @field_validator("audio_path")
    @classmethod
    def audio_path_must_exist(cls, v: str) -> str:
        return validate_audio_path(v)


class TranscribeResponse(BaseModel):
    transcript: dict[str, Any]
    timestamp: str
    partial_analysis: dict[str, Any] | None = Field(
        None,
        description="Incremental partial pipeline snapshot when run_partial_analysis=true",
    )
    customer: CustomerRef | None = Field(
        None, description="Resolved customer routing context when a registry is active"
    )
    call_id: str | None = Field(
        None, description="Server-issued call identity for persisted artifacts"
    )
    agent_id: str | None = Field(None, description="Server-controlled attributed agent id")
    assignment_status: str | None = Field(None, description="Server-controlled assignment status")
    assignment_source: str | None = Field(None, description="Server-controlled assignment source")
    occurred_at: str | None = Field(None, description="UTC ISO-8601 call occurrence timestamp")
    call_type: str | None = Field(None, description="Normalized call/case type")
    revision: int | None = Field(None, description="Server call record revision")


class TranscribeJobStatus(BaseModel):
    job_id: str
    kind: str
    status: str
    created_at: str
    cancelled: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)


class TranscribeJobListResponse(BaseModel):
    jobs: list[dict[str, Any]]
    timestamp: str


class TranscribeJobCancelResponse(BaseModel):
    job_id: str
    cancelled: bool
    timestamp: str


# ---------------------------------------------------------------------------
# /analyze_conversation
# ---------------------------------------------------------------------------


class AnalyzeConversationRequest(AsrParamsMixin):
    audio_path: str = Field(..., description="Path to audio file accessible by the server")
    original_filename: str | None = Field(
        None,
        description="Original upload filename; used for customer identification when a customer registry is active",
    )
    word_timestamps: bool = Field(False)
    return_all_scores: bool = Field(True)
    use_full_pipeline: bool = Field(
        False,
        description="Use CallAnalysisPipeline (PII, QA, agent metrics) instead of light transcribe+sentiment path",
    )
    sentiment_profile: str = Field(
        "callcenter",
        description="Sentiment profile for light path (call, callcenter, default, ...)",
    )
    sentiment_model: str | None = Field(None, description="Optional override for sentiment model")
    lexicon_file: str | None = Field(None)
    lexicon_weight: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator("audio_path")
    @classmethod
    def audio_path_must_exist(cls, v: str) -> str:
        return validate_audio_path(v)

    @field_validator("lexicon_file")
    @classmethod
    def lexicon_file_must_be_allowed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_lexicon_path(v)


class SegmentSentiment(BaseModel):
    index: int
    start: float | None
    end: float | None
    text: str
    label: str
    score: float
    negativ: float | None = None
    neutral: float | None = None
    positiv: float | None = None
    intent: str | None = None
    intent_confidence: float | None = None


class AnalyzeConversationResponse(BaseModel):
    transcript: dict[str, Any]
    segment_sentiments: list[SegmentSentiment]
    meta: dict[str, Any]
    timestamp: str
    pipeline_results: dict[str, Any] | None = Field(
        None,
        description="Full analyzer output when use_full_pipeline=True (agent_performance, qa, pii_redaction, ...)",
    )


# ---------------------------------------------------------------------------
# /batch_transcribe
# ---------------------------------------------------------------------------


class BatchTranscribeRequest(AsrParamsMixin):
    audio_paths: list[str] | None = None
    directory: str | None = None
    glob: str | None = Field(None, description="Glob pattern within directory, e.g. **/*.wav")
    recursive: bool = True
    limit: int | None = Field(None, ge=1)
    workers: int = Field(1, ge=1, le=8)
    worker_timeout: float = Field(300.0, gt=0.0, description="Per-file worker timeout in seconds")
    word_timestamps: bool = Field(True)

    @field_validator("directory")
    @classmethod
    def directory_must_exist(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_directory_path(v)

    @field_validator("audio_paths")
    @classmethod
    def audio_paths_must_be_allowed(cls, v: list[str] | None) -> list[str] | None:
        if not v:
            return v
        return [validate_batch_audio_input(p) for p in v]

    @model_validator(mode="after")
    def require_audio_source(self) -> BatchTranscribeRequest:
        if not self.audio_paths and not self.directory:
            raise ValueError("Either audio_paths or directory must be provided")
        return self


class BatchTranscribeItem(BaseModel):
    file: str
    transcript: dict[str, Any] | None = None
    error: str | None = None


class BatchTranscribeResponse(BaseModel):
    items: list[BatchTranscribeItem]
    ok: int
    failed: int
    total: int
    timestamp: str


# ---------------------------------------------------------------------------
# /upload
# ---------------------------------------------------------------------------


class CustomerRef(BaseModel):
    """Customer identity resolved from the original filename.

    Routing context only — not authentication or authorization.
    """

    customer_id: str
    display_name: str
    analyzer_profile: str
    registry_version: int
    config_fingerprint: str


class UploadResponse(BaseModel):
    """Response from POST /upload."""

    audio_path: str = Field(..., description="Validated server-side path to uploaded file")
    filename: str = Field(..., description="Original filename from upload")
    size_bytes: int = Field(..., description="File size in bytes")
    customer: CustomerRef | None = Field(
        None, description="Resolved customer context when a customer registry is active"
    )
    timestamp: str


# ---------------------------------------------------------------------------
# /batch_analyze_conversation
# ---------------------------------------------------------------------------


class BatchAnalyzeConversationRequest(AsrParamsMixin):
    audio_paths: list[str] | None = None
    directory: str | None = None
    glob: str | None = Field(None)
    recursive: bool = True
    limit: int | None = Field(None, ge=1)
    workers: int = Field(1, ge=1, le=8)
    worker_timeout: float = Field(300.0, gt=0.0, description="Per-file worker timeout in seconds")
    word_timestamps: bool = Field(False)
    # Sentiment
    sentiment_profile: str = Field("callcenter", description="Sentiment profile for light path")
    sentiment_model: str | None = Field(None)
    sentiment_batch_size: int = Field(
        16, ge=1, le=128, description="Batch size for sentiment inference"
    )
    lexicon_file: str | None = Field(None)
    lexicon_weight: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator("directory")
    @classmethod
    def directory_must_exist(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_directory_path(v)

    @field_validator("audio_paths")
    @classmethod
    def audio_paths_must_be_allowed(cls, v: list[str] | None) -> list[str] | None:
        if not v:
            return v
        return [validate_batch_audio_input(p) for p in v]

    @field_validator("lexicon_file")
    @classmethod
    def lexicon_file_must_be_allowed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_lexicon_path(v)

    @model_validator(mode="after")
    def require_audio_source(self) -> BatchAnalyzeConversationRequest:
        if not self.audio_paths and not self.directory:
            raise ValueError("Either audio_paths or directory must be provided")
        return self


class BatchAnalyzeConversationItem(BaseModel):
    file: str
    transcript: dict[str, Any] | None = None
    segment_sentiments: list[SegmentSentiment] | None = None
    meta: dict[str, Any] | None = None
    error: str | None = None


class BatchAnalyzeConversationResponse(BaseModel):
    items: list[BatchAnalyzeConversationItem]
    ok: int
    failed: int
    total: int
    timestamp: str


# ---------------------------------------------------------------------------
# /scan_process
# ---------------------------------------------------------------------------


class ScanProcessRequest(AsrParamsMixin):
    directory: str = Field(..., description="Directory to scan")
    pattern: str | None = Field(
        None, description="Glob pattern relative to directory (e.g., **/*.wav)"
    )
    recursive: bool = True
    batch_size: int = Field(4, ge=1, le=64, description="Number of files per processing batch")
    max_files: int | None = Field(None, ge=1)
    state_file: str | None = Field(None, description="Optional JSON file to track processed files")
    workers: int = Field(1, ge=1, le=8, description="Parallel workers per batch")
    worker_timeout: float = Field(300.0, gt=0.0, description="Per-file worker timeout in seconds")
    operation: str = Field("transcribe", description="transcribe | analyze_conversation")
    word_timestamps: bool = Field(False)
    use_full_pipeline: bool = Field(
        False,
        description="When operation=analyze_conversation, use full CallAnalysisPipeline per file",
    )
    # Sentiment (used when operation=analyze_conversation)
    sentiment_profile: str = Field(
        "callcenter", description="Sentiment profile for light analyze path"
    )
    sentiment_model: str | None = Field(None)
    sentiment_batch_size: int = Field(
        16, ge=1, le=128, description="Batch size for sentiment inference"
    )
    lexicon_file: str | None = Field(None)
    lexicon_weight: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator("directory")
    @classmethod
    def directory_must_exist(cls, v: str) -> str:
        return validate_directory_path(v)

    @field_validator("state_file")
    @classmethod
    def state_file_must_be_allowed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_state_file_path(v)

    @field_validator("lexicon_file")
    @classmethod
    def lexicon_file_must_be_allowed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return validate_lexicon_path(v)

    @field_validator("operation")
    @classmethod
    def operation_must_be_valid(cls, v: str) -> str:
        if v not in {"transcribe", "analyze_conversation"}:
            raise ValueError(f"operation must be 'transcribe' or 'analyze_conversation', got {v!r}")
        return v


class ScanItem(BaseModel):
    file: str
    ok: bool
    error: str | None = None
    data: dict[str, Any] | None = None
    batch_index: int


class ScanProcessResponse(BaseModel):
    items: list[ScanItem]
    ok: int
    failed: int
    total: int
    skipped: int
    timestamp: str


# ---------------------------------------------------------------------------
# /analyze_pipeline
# ---------------------------------------------------------------------------


class PipelineRequest(_CallAttributionInputMixin):
    """Request for the full call analysis pipeline."""

    segments: list[dict[str, Any]] = Field(
        ...,
        description="ASR segments with 'text' and optionally 'speaker' keys",
    )
    profile: str = Field(
        "default",
        description="Analysis profile (callcenter, sales, complaint, support, teknisk_support, ...)",
    )
    selected_analyzers: list[str] | None = Field(
        None,
        description="Explicit analyzer subset (overrides profile default_selected; deps auto-resolved)",
    )
    async_analyzers: bool = Field(
        False,
        description="Run independent analyzers in parallel within dependency levels",
    )
    sentiment_model: str | None = Field(None, description="Optional sentiment model override")
    device: str = Field("auto")
    # LLM deep analysis (Fas 3)
    use_mistral_llm: bool = Field(False, description="Enable LLM holistic analysis")
    llm_model: str | None = Field(None, description="Override LLM model slug")
    deep_analysis: bool = Field(False, description="Force deep LLM path")
    analysis_perspective: str | None = Field(
        None,
        description=(
            "Optional analysis perspective id from GET /llm/analysis-profiles "
            "(e.g. cost_saver, coaching_qa, holistic_deep). Auto-picks paid model by cost/quality."
        ),
    )
    llm_api_key: str | None = Field(
        None,
        description="Deprecated: prefer X-OpenRouter-Key header. Requires API_ALLOW_CLIENT_LLM_KEY.",
    )
    provider: str = Field(
        "openrouter",
        description="LLM provider: openrouter|groq|mistral|nvidia|cerebras|auto|free_sequential|sv_optimal",
        pattern=r"^(openrouter|groq|mistral|nvidia|cerebras|lmstudio|auto|free_sequential|sv_optimal|router)$",
    )
    groq_eu_residency: bool = Field(
        False,
        description="GDPR gate for Groq: affirm EU data residency (default: OFF).",
    )
    original_filename: str | None = Field(
        None,
        description="Original upload filename; used for customer identification when a customer registry is active",
    )
    call_id: str | None = Field(
        None,
        description="Server-issued call id from POST /transcribe; reused for report persistence",
    )
    call_ending: (
        Literal["normal", "recording_cut", "dropped_call", "handover", "missing_ending"] | None
    ) = Field(
        None,
        description="Optional explicit call ending classification (e.g. recording_cut, dropped_call, handover).",
    )

    @field_validator("segments")
    @classmethod
    def segments_must_not_be_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not v:
            raise ValueError("segments must not be empty")
        if len(v) > MAX_SEGMENTS_PER_CALL:
            raise ValueError(f"segments must have at most {MAX_SEGMENTS_PER_CALL} items")
        return v


class AnalysisJobRequest(_CallAttributionInputMixin):
    """Long-running post-transcription analysis submitted to the bounded local queue."""

    segments: list[dict[str, Any]]
    profile: str = "callcenter"
    selected_analyzers: list[str] | None = None
    sentiment_model: str | None = None
    device: Literal["cpu"] = "cpu"
    use_mistral_llm: bool = True
    llm_model: str | None = None
    deep_analysis: bool = True
    provider: Literal["lmstudio"] = "lmstudio"
    original_filename: str | None = None
    call_id: str | None = None

    @field_validator("segments")
    @classmethod
    def validate_long_segments(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not value:
            raise ValueError("segments must not be empty")
        if len(value) > MAX_ANALYSIS_JOB_SEGMENTS:
            raise ValueError(f"segments must have at most {MAX_ANALYSIS_JOB_SEGMENTS} items")
        chars = sum(len(str(segment.get("text") or "")) for segment in value)
        if chars > MAX_ANALYSIS_JOB_TEXT_CHARS:
            raise ValueError(
                f"segment text must have at most {MAX_ANALYSIS_JOB_TEXT_CHARS} characters"
            )
        return value


class AnalysisJobStatusResponse(BaseModel):
    """Public state for a queued or completed analysis job."""

    job_id: str
    status: str
    created_at: str
    updated_at: str
    phase: str
    error_code: str | None = None
    result_available: bool = False
    cancel_requested: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)


class AnalysisJobCancelResponse(BaseModel):
    """Cancellation acknowledgement for an analysis job."""

    job_id: str
    status: str


class PartialPipelineRequest(BaseModel):
    """Incremental / partial analysis (streaming-friendly local path)."""

    segments: list[dict[str, Any]] = Field(
        ...,
        description="New or windowed ASR segments since last partial update",
    )
    previous_results: dict[str, Any] | None = Field(
        None,
        description="Prior partial results to merge (aspect/sentiment lists append)",
    )
    profile: str = Field("callcenter")
    selected_analyzers: list[str] | None = None
    reconcile: bool = Field(
        False,
        description="If true, run holistic LLM reconciliation (hangup / periodic)",
    )
    sentiment_model: str | None = None
    device: str = Field("auto")
    use_mistral_llm: bool = False
    llm_model: str | None = None
    deep_analysis: bool = False
    llm_api_key: str | None = Field(
        None,
        description="Deprecated: prefer X-OpenRouter-Key header.",
    )
    provider: str = Field(
        "openrouter",
        pattern=r"^(openrouter|groq|mistral|nvidia|cerebras|lmstudio|auto|free_sequential|sv_optimal|router)$",
    )
    groq_eu_residency: bool = False
    original_filename: str | None = Field(
        None, description="Original upload filename for customer identification"
    )
    call_id: str | None = None

    @field_validator("segments")
    @classmethod
    def segments_must_not_be_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not v:
            raise ValueError("segments must not be empty")
        if len(v) > MAX_SEGMENTS_PER_CALL:
            raise ValueError(f"segments must have at most {MAX_SEGMENTS_PER_CALL} items")
        return v


# ---------------------------------------------------------------------------
# Typed analyzer output models (Fas 5 — full analyzer surface in API/UI)
# These mirror the dict shapes returned by each analyzer in src/analysis/.
# `PipelineResponse.results` stays `dict[str, Any]` for backward compatibility,
# but these models document the expected shape and can be used for validation.
# ---------------------------------------------------------------------------


class EmotionSegmentResult(BaseModel):
    """Per-segment emotion output from the `emotion` analyzer."""

    primary: str = Field(
        ...,
        description="Primary emotion label (frustration, ilska, besvikelse, förvirring, tillfredsställelse, neutral, oro, glädje)",
    )
    scores: dict[str, float] = Field(default_factory=dict, description="Score per emotion label")
    speaker: str | None = None


class AspectItem(BaseModel):
    """One aspect-based sentiment item from the `aspect` analyzer or claim chart."""

    aspect: str
    sentiment: str = Field(..., description="positive | negative | neutral")
    score: float = 0.0
    evidence: str | None = None
    evidence_spans: list[dict[str, Any]] | None = Field(
        None, description="Shared EvidenceSpan dicts (quote + optional timing)"
    )
    start: float | None = None
    end: float | None = None
    speaker: str | None = None
    source: str | None = Field(None, description="local_absa | llm_refined")
    related_to: list[str] | None = None


class DerivedCallSentiment(BaseModel):
    """Call-level sentiment derived from aspect claims (secondary to aspects)."""

    label: str = "neutral"
    score: float = 0.0
    aspect_count: int = 0
    by_aspect: dict[str, float] = Field(default_factory=dict)
    source: str = "derived_from_aspects"


class UnavailableResult(BaseModel):
    """Honest degradation marker when deep path is required."""

    status: Literal["unavailable"] = "unavailable"
    reason: str = "requires_deep_path"
    analyzer: str | None = None
    message: str | None = None
    value: Any = None


class TrajectoryResult(BaseModel):
    """Output from the `trajectory` analyzer."""

    customer_sentiment_slope: float = 0.0
    escalation_events: int = 0
    escalation_event_details: list[dict[str, Any]] = Field(default_factory=list)
    peak_frustration_turn: int | None = None
    sentiment_trend: list[float] = Field(default_factory=list)


class RootCauseItem(BaseModel):
    cause: str
    count: int = 1
    recommendation: str | None = None


class RootCauseResult(BaseModel):
    """Output from the `root_cause` analyzer."""

    root_causes: list[RootCauseItem] = Field(default_factory=list)
    top_root_cause: str | None = None
    evidence_examples: list[dict[str, Any]] = Field(default_factory=list)
    overall_risk: str = Field("low", description="low | medium | high")
    message: str | None = None


class CoachingInsightItem(BaseModel):
    rule_id: str
    priority: str = Field(..., description="high | medium | low")
    recommendation: str
    evidence: Any = None


class CoachingResult(BaseModel):
    """Output from the `actionable_coaching` analyzer."""

    coaching_insights: list[CoachingInsightItem] = Field(default_factory=list)
    top_recommendation: str | None = None
    insight_count: int = 0


class CoachingEvidenceRefPayload(BaseModel):
    """Verified turn/quote reference backing a coaching item."""

    turn_id: str
    role: Literal["agent", "customer", "unknown"] = "unknown"
    quote: str
    speaker_source: str | None = None
    start: float | None = None
    end: float | None = None
    timing_source: Literal["word_timestamps", "segment_fallback", "missing"] = "missing"
    segment_indices: list[int] = Field(default_factory=list)


class CoachingV2Recommendation(BaseModel):
    """Verified recommendation entry in `coaching_v2`."""

    id: str
    category: str
    priority: Literal["high", "medium", "low"]
    observation: str
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)
    reviewed_range: list[str] = Field(default_factory=list)
    alternative: str | None = None
    potential_impact: str | None = None
    exercise: str
    follow_up_metric: str
    source: Literal["llm", "rule", "human"] = "llm"
    review_status: Literal["pending", "accepted", "modified", "rejected"] = "pending"
    verified: bool = True
    verification_note: str | None = None


class CoachingV2LocalObservation(BaseModel):
    """Deterministic rule-based coaching observation."""

    id: str
    rule_id: str
    category: str = "general"
    priority: Literal["high", "medium", "low"] = "medium"
    observation: str
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)
    source: Literal["rule"] = "rule"
    review_status: Literal["pending", "accepted", "modified", "rejected"] = "pending"


class CoachingV2Strength(BaseModel):
    """Concrete agent strength strictly backed by verified turn evidence."""

    id: str
    description: str
    source: Literal["llm", "rule", "human"] = "rule"
    review_status: Literal["pending", "accepted", "modified", "rejected"] = "pending"
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)


class CoachingV2Conflict(BaseModel):
    """Conflicting local/LLM/QA signal flagged for coach review."""

    code: str
    summary: str
    signals: list[str] = Field(default_factory=list)
    requires_coach_review: bool = True


class CoachingV2Limitation(BaseModel):
    """Explicit limitation / honest degradation note for the coaching view."""

    code: str
    message: str
    source: Literal["system", "llm", "rule"] = "system"


class CoachingV2Result(BaseModel):
    """Typed coaching view contract separating verified LLM, rules, strengths, conflicts, and limitations."""

    method_version: str = "coaching_v2"
    max_primary_recommendations: int = 2
    llm_used: bool = False
    llm_status: Literal[
        "verified",
        "legacy_unverified",
        "disabled",
        "unavailable",
        "no_verified_recs",
    ] = "disabled"
    local_coaching_status: Literal["available", "unavailable", "empty"] = "empty"
    rejected_llm_count: int = 0
    rejected_llm_reasons: list[str] = Field(default_factory=list)
    legacy_unverified_count: int = 0
    verification_disclaimer: str = ""
    verified_llm_recommendations: list[CoachingV2Recommendation] = Field(default_factory=list)
    local_observations: list[CoachingV2LocalObservation] = Field(default_factory=list)
    strengths: list[CoachingV2Strength] = Field(default_factory=list)
    conflicting_signals: list[CoachingV2Conflict] = Field(default_factory=list)
    limitations: list[CoachingV2Limitation] = Field(default_factory=list)


class CustomerEffortSegment(BaseModel):
    speaker: str | None = None
    start: float = 0.0
    end: float = 0.0
    effort_score: float = 0.0


class CustomerEffortResult(BaseModel):
    """Output from the `customer_effort` analyzer."""

    overall_ces: float = 0.0
    scale: str = "0-100 (högre = mer effort/frustration)"
    per_segment: list[CustomerEffortSegment] = Field(default_factory=list)
    coaching_tips: list[str] = Field(default_factory=list)


class ActiveListeningResult(BaseModel):
    """Output from the `active_listening` analyzer."""

    listening_score: float | None = None
    backchannel_count: int = 0
    status: str | None = None
    reason: str | None = None
    speaker_balance: dict[str, float] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)
    overlap_seconds: float | None = None
    review_overlap: bool | None = None
    automatic_penalty: bool | None = None
    positive_pause_count: int | None = None
    interventions: int | None = None
    timing_status: str | None = None
    unknown_role_time_ratio: float | None = None
    method_version: str | None = None


class EmpathySegment(BaseModel):
    speaker: str | None = None
    start: float | None = None
    empathy_score: float = 0.0
    evidence: list[str] = Field(default_factory=list)


class EmpathyResult(BaseModel):
    """Output from the `empathy` analyzer."""

    overall_empathy: float = 50.0
    scale: str = "0-100 (högre = bättre empati)"
    per_segment: list[EmpathySegment] = Field(default_factory=list)
    coaching_tips: list[str] = Field(default_factory=list)


class ResolutionProbabilityResult(BaseModel):
    """Output from the `resolution_probability` analyzer."""

    resolution_probability: float | None = None
    experimental_probability: float | None = None
    experimental_method_version: str = "experimental_heuristic_v1"
    calibrated: bool = False
    is_verified_fcr: bool = False
    resolution_status: str = "not_evaluable"
    closure_status: str = "not_evaluable"
    ending_type: str = "normal"
    customer_recovery: bool | None = None
    customer_observations: int = 0
    confidence: float | None = None
    recommended_action: str = ""
    factors: dict[str, Any] = Field(default_factory=dict)


class TrackedNeedPayload(BaseModel):
    """Per-need tracking entry with local ID and evidence anchor (PR 07)."""

    need_id: str
    topic_key: str
    summary: str | None = None
    label: str | None = None
    opening_turn: str
    affected_turns: list[str] = Field(default_factory=list)
    status: str = "unresolved"
    action_taken: str | None = None
    action_turns: list[str] = Field(default_factory=list)
    owner: bool | None = None
    contact_channel: str | None = None
    timeframe: bool | None = None
    remaining_obstacle: str | None = None
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)


class PhaseTransitionPayload(BaseModel):
    """Ordered conversation phase step allowing controlled backtracking (PR 07)."""

    turn_id: str
    role: Literal["agent", "customer", "unknown"] = "unknown"
    phase: str
    previous_phase: str | None = None
    returned_to_earlier_phase: bool = False
    need_ids: list[str] = Field(default_factory=list)
    event: str = "utterance"


class ControlDimensionPayload(BaseModel):
    """Evaluated status, countercheck marker, and turn evidence for one control dimension."""

    status: Literal["passed", "failed", "not_applicable", "not_evaluable"]
    reason: str
    countercheck_applied: str | None = None
    turn_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)


class ConversationControlResult(BaseModel):
    """Typed output from the `conversation_control` analyzer (PR 07)."""

    method_version: str = "conversation_control_v1"
    status: Literal["evaluated", "partial", "not_evaluable"] = "not_evaluable"
    transcript_completeness: Literal["complete", "missing_opening", "partial_history"] = "complete"
    ending_type: str = "normal"
    has_verified_agent: bool = False
    needs: list[TrackedNeedPayload] = Field(default_factory=list)
    needs_count: int = 0
    open_needs_count: int = 0
    returned_to_earlier_phase: bool = False
    phase_timeline: list[PhaseTransitionPayload] = Field(default_factory=list)
    repeated_question_review: bool = False
    progression_evidence: list[str] = Field(default_factory=list)
    dimensions: dict[str, ControlDimensionPayload] = Field(default_factory=dict)
    what_is_missing: list[str] = Field(default_factory=list)
    llm_enrichment: dict[str, Any] | None = None


class HandoverAssessmentPayload(BaseModel):
    """Separate handover quality assessment for transferred calls (PR 07)."""

    applicable: bool = False
    status: Literal["passed", "failed", "not_applicable", "not_evaluable"] = "not_applicable"
    warm_handover: bool = False
    context_transferred: bool = False
    customer_informed: bool = False
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)


class CallClosureResult(BaseModel):
    """Typed output from the `call_closure` analyzer (PR 07)."""

    method_version: str = "call_closure_v1"
    status: Literal["evaluated", "partial", "not_evaluable"] = "not_evaluable"
    transcript_completeness: Literal["complete", "missing_opening", "partial_history"] = "complete"
    ending_type: str = "normal"
    normal_closing_status: Literal["passed", "failed", "not_applicable", "not_evaluable"] = (
        "not_evaluable"
    )
    closure_status: str = "not_evaluable"
    closure_reason: str = ""
    closing_penalty: bool = False
    resolution_status: Literal[
        "confirmed_resolved",
        "agent_reported",
        "partially_resolved",
        "pending",
        "unresolved",
        "not_evaluable",
    ] = "not_evaluable"
    confirmed_resolved: bool = False
    needs_total: int = 0
    open_needs_count: int = 0
    open_need_ids: list[str] = Field(default_factory=list)
    needs_summary: list[dict[str, Any]] = Field(default_factory=list)
    ownership: dict[str, Any] = Field(default_factory=dict)
    handover_assessment: HandoverAssessmentPayload = Field(
        default_factory=HandoverAssessmentPayload
    )
    evidence_refs: list[CoachingEvidenceRefPayload] = Field(default_factory=list)
    what_is_missing: list[str] = Field(default_factory=list)
    llm_enrichment: dict[str, Any] | None = None


class JourneyStage(BaseModel):
    stage: str
    start: float = 0.0
    speaker: str | None = None
    text_snippet: str = ""
    intent: str | None = None
    sentiment: str | None = None


class MultiTurnJourneyResult(BaseModel):
    """Output from the `multi_turn_journey` analyzer."""

    journey_stages: list[JourneyStage] = Field(default_factory=list)
    resolved: bool = False
    unresolved_count: int = 0
    key_turning_points: list[dict[str, Any]] = Field(default_factory=list)
    recommendation: str | None = None
    message: str | None = None


class UpsellOpportunity(BaseModel):
    speaker: str | None = None
    start: float = 0.0
    end: float = 0.0
    confidence: float = 0.0
    signals: list[str] = Field(default_factory=list)
    suggested_action: str = ""
    evidence: str = ""


class UpsellResult(BaseModel):
    """Output from the `upsell_opportunity` analyzer."""

    opportunities: list[UpsellOpportunity] = Field(default_factory=list)
    count: int = 0
    recommendation: str | None = None


class DialectSensitivityResult(BaseModel):
    """Output from the `dialect_sensitivity` analyzer."""

    dialect_risk_level: str = Field("low", description="low | medium | high")
    flagged_segments: list[dict[str, Any]] = Field(default_factory=list)
    total_dialect_hits: int = 0
    slang_count: int = 0
    recommendation: str | None = None


class ComplianceRiskResult(BaseModel):
    """Output from the `compliance_risk` analyzer."""

    overall_risk_level: str = Field("low", description="low | medium | high")
    flagged_segments: list[dict[str, Any]] = Field(default_factory=list)
    recommendation: str | None = None


class RoleClassifierResult(BaseModel):
    """Output from the `role` analyzer."""

    roles: dict[str, str] = Field(default_factory=dict, description="speaker -> agent|customer")
    role_support: dict[str, float] = Field(default_factory=dict)
    role_sources: dict[str, str] = Field(default_factory=dict)
    talk_ratios: dict[str, float | None] = Field(default_factory=dict)
    question_density: dict[str, float | None] = Field(default_factory=dict)
    lexical_formality: float | None = None
    intervention_count: int | None = None
    sentiment_variance: float | None = None
    num_agent_turns: int = 0
    num_customer_turns: int = 0


class PredictiveResult(BaseModel):
    """Output from the `predictive` analyzer (RiskAnalyzer)."""

    churn_risk: float = 0.0
    escalation_risk: float = 0.0
    satisfaction_score: float = 0.5
    risk_factors: list[str] = Field(default_factory=list)
    risk_level: str = Field("low", description="low | medium | high | critical")
    recommended_action: str | None = None


class AnalyzerResults(BaseModel):
    """Typed view of `PipelineResponse.results`.

    All fields are optional because analyzers may be skipped (profile config,
    LLM deep path, or graceful degradation). Consumers should null-check each
    field before rendering.
    """

    emotion: list[EmotionSegmentResult] | None = None
    aspect: list[AspectItem] | None = None
    aspect_claims: list[AspectItem] | None = Field(
        None, description="Primary product unit: aspect claim charts with evidence"
    )
    derived_call_sentiment: DerivedCallSentiment | None = None
    trajectory: TrajectoryResult | UnavailableResult | None = None
    root_cause: RootCauseResult | UnavailableResult | None = None
    actionable_coaching: CoachingResult | UnavailableResult | None = None
    coaching_v2: CoachingV2Result | None = None
    customer_effort: CustomerEffortResult | None = None
    active_listening: ActiveListeningResult | None = None
    empathy: EmpathyResult | UnavailableResult | None = None
    resolution_probability: ResolutionProbabilityResult | None = None
    conversation_control: ConversationControlResult | None = None
    call_closure: CallClosureResult | None = None
    multi_turn_journey: MultiTurnJourneyResult | None = None
    upsell_opportunity: UpsellResult | None = None
    dialect_sensitivity: DialectSensitivityResult | None = None
    compliance_risk: ComplianceRiskResult | None = None
    role: RoleClassifierResult | None = None
    predictive: PredictiveResult | None = None
    # Fas 4 enrichment (already present but typed here for documentation)
    agent_performance: dict[str, Any] | None = None
    qa: dict[str, Any] | None = None
    agent_assessment: dict[str, Any] | None = None
    agent_assessment_local: dict[str, Any] | None = None
    customer_metrics: dict[str, Any] | None = None
    pii_redaction: dict[str, Any] | None = None
    alerts: list[dict[str, Any]] | None = None
    llm_judge: dict[str, Any] | None = None
    override_provenance: list[dict[str, Any]] | None = None
    deep_path_ccp: dict[str, Any] | None = None
    degradation: dict[str, Any] | None = None
    partial: dict[str, Any] | None = None
    analyzer_routing: dict[str, Any] | None = None


class PipelineResponse(BaseModel):
    """Response from the full call analysis pipeline.

    Fas 4 additions: `results` contains the full analyzer output dict (including
    "agent_performance", "qa"/"compliance_qa", "agent_assessment", "customer_metrics",
    "agent_assessment_local" etc.). This makes the new call-center features
    available over the API as required by the plan.

    Fas 5: `analyzer_results` provides a typed view of the same data for
    documentation and type-safe consumers. `results` stays `dict[str, Any]`
    for backward compatibility.
    """

    sentiment_results: list[dict[str, Any]]
    intent_results: list[dict[str, Any]]
    summary: dict[str, Any]
    topics: dict[str, Any]
    insights: dict[str, Any]
    risks: dict[str, Any]
    processing_time_s: float
    timestamp: str
    segments: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Server-side segments after early PII redaction (may differ from the request).",
    )
    diarization: dict[str, Any] | None = Field(
        None,
        description="Diarization payload when the audio path ran speaker attribution.",
    )
    llm: dict[str, Any] = Field(
        default_factory=dict,
        description="Mistral/OpenRouter holistic analysis (when --use-mistral-llm or deep path enabled)",
    )
    results: dict[str, Any] = Field(
        default_factory=dict,
        description="Complete analyzer results (Fas4: agent_performance, qa, agent_assessment, customer_metrics, ...). Use this for new call center features.",
    )
    analyzer_results: AnalyzerResults | None = Field(
        None,
        description="Typed view of `results` (Fas 5). Null when no analyzers ran or for backward-compatible clients.",
    )
    degraded: list[str] = Field(
        default_factory=list,
        description="Graceful-degradation reasons (LLM skipped, analyzers unavailable, etc.). Empty = full path.",
    )
    mode: str = Field(
        "full",
        description="'full' when no degradation; 'degraded' when one or more optional components were skipped.",
    )
    customer: CustomerRef | None = Field(
        None, description="Resolved customer routing context when a registry is active"
    )
    call_id: str | None = Field(
        None, description="Server-issued call identity for persisted artifacts"
    )
    persisted: bool = Field(
        False, description="True when report + customer metadata were written to the call store"
    )
    agent_id: str | None = Field(None, description="Server-controlled attributed agent id")
    assignment_status: str | None = Field(None, description="Server-controlled assignment status")
    assignment_source: str | None = Field(None, description="Server-controlled assignment source")
    occurred_at: str | None = Field(None, description="UTC ISO-8601 call occurrence timestamp")
    call_type: str | None = Field(None, description="Normalized call/case type")
    revision: int | None = Field(None, description="Server call record revision")


class PipelineCompareRequest(BaseModel):
    """Run the same segments through multiple LLM models for A/B comparison."""

    segments: list[dict[str, Any]] = Field(
        ...,
        description="ASR segments with 'text' and optionally 'speaker' keys",
    )
    models: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="OpenRouter model slugs (max 3)",
    )
    profile: str = Field("callcenter", description="Analysis profile")
    selected_analyzers: list[str] | None = None
    sentiment_model: str | None = None
    device: str = Field("auto")
    deep_analysis: bool = Field(True, description="Force deep LLM path for comparison")
    cost_budget_usd: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Total USD budget across all model runs (default: profile cost_budget_per_call)",
    )
    llm_api_key: str | None = None
    provider: str = Field(
        "openrouter",
        pattern=r"^(openrouter|groq|mistral|nvidia|cerebras|lmstudio|auto|free_sequential|sv_optimal|router)$",
    )
    groq_eu_residency: bool = False
    original_filename: str | None = Field(
        None,
        description="Original upload filename; used for customer identification when a customer registry is active",
    )

    @field_validator("segments")
    @classmethod
    def segments_must_not_be_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not v:
            raise ValueError("segments must not be empty")
        if len(v) > MAX_SEGMENTS_PER_CALL:
            raise ValueError(f"segments must have at most {MAX_SEGMENTS_PER_CALL} items")
        return v


class ModelCompareResult(BaseModel):
    """Single model run in a compare batch."""

    model: str
    processing_time_s: float
    llm_cost_usd: float | None = None
    qa_score: float | None = None
    sentiment_label: str | None = None
    llm_trajectory: str | None = None
    response: PipelineResponse


class PipelineCompareResponse(BaseModel):
    """Side-by-side pipeline results for multiple LLM models."""

    models: list[str]
    results: dict[str, ModelCompareResult]
    total_cost_usd: float | None = None
    total_processing_time_s: float
    budget_usd: float | None = None
    budget_exceeded: bool = False
    timestamp: str


def _safe_parse(model_cls: type[BaseModel], data: Any) -> Any | None:
    """Best-effort parse of an analyzer output dict into a typed model.

    Returns None on failure so that one malformed analyzer output does not
    break the whole response.
    """
    if data is None:
        return None
    try:
        return model_cls.model_validate(data)
    except Exception:  # noqa: BLE001 — graceful degradation for typed view
        return None


def build_analyzer_results(results: dict[str, Any]) -> AnalyzerResults:
    """Build a typed `AnalyzerResults` from the raw `report.results` dict.

    Each analyzer field is parsed best-effort; unparseable fields are left as
    None so the frontend can gracefully skip them.
    """
    if not results:
        return AnalyzerResults.model_construct()

    # emotion + aspect are lists
    emotion_raw = results.get("emotion")
    emotion: list[EmotionSegmentResult] | None = None
    if isinstance(emotion_raw, list):
        emotion_parsed: list[EmotionSegmentResult] = []
        for item in emotion_raw:
            if isinstance(item, dict):
                parsed = _safe_parse(EmotionSegmentResult, item)
                if parsed is not None:
                    emotion_parsed.append(parsed)
        emotion = emotion_parsed or None

    aspect_raw = results.get("aspect")
    aspect: list[AspectItem] | None = None
    if isinstance(aspect_raw, list):
        aspect_parsed: list[AspectItem] = []
        for item in aspect_raw:
            if isinstance(item, dict):
                parsed = _safe_parse(AspectItem, item)
                if parsed is not None:
                    aspect_parsed.append(parsed)
        aspect = aspect_parsed or None

    claims_raw = results.get("aspect_claims")
    aspect_claims: list[AspectItem] | None = None
    if isinstance(claims_raw, list):
        claims_parsed: list[AspectItem] = []
        for item in claims_raw:
            if isinstance(item, dict):
                parsed = _safe_parse(AspectItem, item)
                if parsed is not None:
                    claims_parsed.append(parsed)
        aspect_claims = claims_parsed or None

    def _parse_or_unavailable(model_cls: type[BaseModel], raw: Any) -> Any | None:
        if isinstance(raw, dict) and raw.get("status") == "unavailable":
            return _safe_parse(UnavailableResult, raw)
        return _safe_parse(model_cls, raw)

    coaching_v2 = _safe_parse(CoachingV2Result, results.get("coaching_v2"))
    if coaching_v2 is None and any(
        key in results
        for key in (
            "agent_assessment",
            "actionable_coaching",
            "qa",
            "agent_performance",
            "active_listening",
            "resolution_probability",
            "llm",
            "llm_telemetry",
        )
    ):
        from ...coaching_v2 import build_coaching_v2

        coaching_v2 = _safe_parse(CoachingV2Result, build_coaching_v2(results))

    return AnalyzerResults(
        emotion=emotion,
        aspect=aspect,
        aspect_claims=aspect_claims,
        derived_call_sentiment=_safe_parse(
            DerivedCallSentiment, results.get("derived_call_sentiment")
        ),
        trajectory=_parse_or_unavailable(TrajectoryResult, results.get("trajectory")),
        root_cause=_parse_or_unavailable(RootCauseResult, results.get("root_cause")),
        actionable_coaching=_parse_or_unavailable(
            CoachingResult, results.get("actionable_coaching")
        ),
        coaching_v2=coaching_v2,
        customer_effort=_safe_parse(CustomerEffortResult, results.get("customer_effort")),
        active_listening=_safe_parse(ActiveListeningResult, results.get("active_listening")),
        empathy=_parse_or_unavailable(EmpathyResult, results.get("empathy")),
        resolution_probability=_safe_parse(
            ResolutionProbabilityResult, results.get("resolution_probability")
        ),
        conversation_control=_safe_parse(
            ConversationControlResult, results.get("conversation_control")
        ),
        call_closure=_safe_parse(CallClosureResult, results.get("call_closure")),
        multi_turn_journey=_safe_parse(MultiTurnJourneyResult, results.get("multi_turn_journey")),
        upsell_opportunity=_safe_parse(UpsellResult, results.get("upsell_opportunity")),
        dialect_sensitivity=_safe_parse(
            DialectSensitivityResult, results.get("dialect_sensitivity")
        ),
        compliance_risk=_safe_parse(ComplianceRiskResult, results.get("compliance_risk")),
        role=_safe_parse(RoleClassifierResult, results.get("role")),
        predictive=_safe_parse(PredictiveResult, results.get("predictive")),
        # Fas 4 enrichment — kept as dict for forward compatibility
        agent_performance=results.get("agent_performance"),
        qa=results.get("qa"),
        agent_assessment=results.get("agent_assessment"),
        agent_assessment_local=results.get("agent_assessment_local"),
        customer_metrics=results.get("customer_metrics"),
        pii_redaction=results.get("pii_redaction"),
        alerts=results.get("alerts"),
        llm_judge=results.get("llm_judge"),
        override_provenance=results.get("override_provenance"),
        deep_path_ccp=results.get("deep_path_ccp"),
        degradation=results.get("degradation"),
        partial=results.get("partial"),
        analyzer_routing=results.get("analyzer_routing"),
    )


# ---------------------------------------------------------------------------
# Fas 4.5.2: New endpoints for call center features (agent perf, search, insights, qa, alerts)
# These use the extended pipeline methods (cached aggregates, semantic search, etc.)
# ---------------------------------------------------------------------------


def _validate_fas4_segments_list(v: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    if not v:
        raise ValueError("segments_list must not be empty")
    if len(v) > MAX_FAS4_CALLS:
        raise ValueError(f"segments_list must have at most {MAX_FAS4_CALLS} calls")
    for i, call_segs in enumerate(v):
        if not call_segs:
            raise ValueError(f"segments_list[{i}] must not be empty")
        if len(call_segs) > MAX_SEGMENTS_PER_CALL:
            raise ValueError(
                f"segments_list[{i}] must have at most {MAX_SEGMENTS_PER_CALL} segments"
            )
    return v


class Fas4LlmFlags(BaseModel):
    """Shared LLM flags for Fas 4 pipeline endpoints."""

    reanalyze: bool = Field(
        False,
        description="Force re-analysis of all calls; default uses per-call report cache",
    )
    use_mistral_llm: bool = Field(False, description="Enable LLM holistic analysis")
    llm_model: str | None = Field(None, description="Override LLM model slug")
    deep_analysis: bool = Field(False, description="Force deep LLM path")
    llm_api_key: str | None = Field(
        None,
        description="Deprecated: prefer X-OpenRouter-Key header. Requires API_ALLOW_CLIENT_LLM_KEY.",
    )
    provider: str = Field(
        "openrouter",
        description="LLM provider: openrouter|groq|mistral|nvidia|cerebras|auto|free_sequential|sv_optimal",
        pattern=r"^(openrouter|groq|mistral|nvidia|cerebras|lmstudio|auto|free_sequential|sv_optimal|router)$",
    )
    groq_eu_residency: bool = Field(
        False,
        description="GDPR gate for Groq: affirm EU data residency (default: OFF).",
    )
    original_filename: str | None = Field(
        None,
        description="Original upload filename; used for customer identification when a customer registry is active",
    )


class AgentPerformanceRequest(Fas4LlmFlags):
    """Request for /agent_performance endpoint. Provide segments for one or more calls."""

    segments_list: list[list[dict[str, Any]]] = Field(
        ..., description="List of segment lists (one per call)"
    )
    agent_id: str = Field(..., description="Agent identifier to aggregate for")
    window: str = Field("7d", description="Time window e.g. 7d, 30d")
    profile: str = Field("callcenter")

    @field_validator("segments_list")
    @classmethod
    def validate_segments_list(cls, v: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        return _validate_fas4_segments_list(v)

    @field_validator("agent_id")
    @classmethod
    def agent_id_format(cls, v: str) -> str:
        if not _AGENT_ID_RE.match(v):
            raise ValueError(
                "agent_id must be 1-64 chars: alphanumeric start, then letters, digits, . _ -"
            )
        return v

    @model_validator(mode="after")
    def path_agent_matches_body(self) -> AgentPerformanceRequest:
        # Path param validated in router; body agent_id must match when both present
        return self


class AgentPerformanceResponse(BaseModel):
    agent_id: str
    metrics: dict[str, Any]
    cached: bool = False
    selection_source: Literal["submitted_selection"] = "submitted_selection"
    verified_history: bool = False
    selection_warning: str | None = "submitted_selection_not_verified_history"
    timestamp: str


class AgentHistoryPerformanceResponse(BaseModel):
    """Chronological, server-attributed performance rollup from persisted call history."""

    agent_id: str
    selection_source: Literal["server_history"] = "server_history"
    verified_history: Literal[True] = True
    customer_id: str | None = None
    call_type: str | None = None
    time_range: dict[str, Any]
    call_count: int
    included_count: int
    included_call_ids: list[str]
    excluded_count: int
    excluded_by_reason: dict[str, int]
    excluded_individual_call_ids: list[str]
    averages: dict[str, float | None]
    observations: dict[str, int]
    denominators: dict[str, int]
    total_compliance_flags: int
    avg_flags_per_call: float | None = None
    trend_empathy: str
    trend_reason: str | None = None
    by_call_type: dict[str, dict[str, Any]] = Field(default_factory=dict)
    method_version: str
    cached: bool = False
    timestamp: str


class SemanticSearchRequest(Fas4LlmFlags):
    segments_list: list[list[dict[str, Any]]] = Field(
        ..., description="List of calls to index/search over"
    )
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=50)
    filters: dict[str, Any] | None = Field(None)
    profile: str = Field("callcenter")

    @field_validator("segments_list")
    @classmethod
    def validate_segments_list(cls, v: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        return _validate_fas4_segments_list(v)


class SemanticSearchResponse(BaseModel):
    query: str
    hits: list[dict[str, Any]]
    meta: dict[str, Any]
    timestamp: str


class HotTopicsRequest(Fas4LlmFlags):
    segments_list: list[list[dict[str, Any]]]
    window: str = "7d"
    profile: str = "callcenter"

    @field_validator("segments_list")
    @classmethod
    def validate_segments_list(cls, v: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        return _validate_fas4_segments_list(v)


class HotTopicsResponse(BaseModel):
    hot_topics: list[dict[str, Any]]
    meta: dict[str, Any]
    timestamp: str


class QAScoreRequest(Fas4LlmFlags):
    segments: list[dict[str, Any]]
    profile: str = "callcenter"
    call_ending: (
        Literal["normal", "recording_cut", "dropped_call", "handover", "missing_ending"] | None
    ) = Field(
        None,
        description="Optional explicit call ending classification (e.g. recording_cut, dropped_call, handover).",
    )

    @field_validator("segments")
    @classmethod
    def segments_must_not_be_empty(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not v:
            raise ValueError("segments must not be empty")
        if len(v) > MAX_SEGMENTS_PER_CALL:
            raise ValueError(f"segments must have at most {MAX_SEGMENTS_PER_CALL} items")
        return v


class QAScoreResponse(BaseModel):
    qa: dict[str, Any]
    timestamp: str


class AlertsRequest(Fas4LlmFlags):
    segments_list: list[list[dict[str, Any]]] | None = None  # for per call
    aggregate: dict[str, Any] | None = None  # for trend alerts from aggregator
    profile: str = "callcenter"

    @model_validator(mode="after")
    def require_input(self) -> AlertsRequest:
        if not self.segments_list and not self.aggregate:
            raise ValueError("Either segments_list or aggregate must be provided")
        if self.segments_list:
            _validate_fas4_segments_list(self.segments_list)
        return self


class AlertsResponse(BaseModel):
    alerts: list[dict[str, Any]]
    timestamp: str
