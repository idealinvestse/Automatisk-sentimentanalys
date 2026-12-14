"""Pydantic models for structured Mistral/OpenRouter LLM output (Task 3.1.3).

These models define the exact shape of the holistic post-transcription analysis
returned by ConversationMistralAnalyzer (Task 3.1.2).

Design choices & rationale:
- Pydantic v2 BaseModel with Field(..., description=...) for rich documentation that
  also becomes part of the JSON schema sent to OpenRouter (`json_schema` + strict:true).
  This gives the model (Mistral Medium 3.5 / Large 3) very strong guidance on what
  "good" evidence-based Swedish callcenter analysis looks like.
- Strict mode friendly: model_config extra='forbid', no default factories that break
  schema generation, explicit required fields where the LLM must reason.
- Separate small models (AspectItem, RootCause, AgentAssessment, etc.) so the analyzer
  can request task subsets later and so that merging into CallAnalysisReport is granular.
- All textual fields emphasize "evidensspann" (evidence spans) and "reasoning" – this
  is key for callcenter use case: QA teams need to be able to audit *why* the LLM
  reached a conclusion on a real Swedish conversation (compliance, coaching).
- Swedish-first: descriptions and examples are in Swedish where they reflect output
  language. The LLM is instructed (in the analyzer prompt) to produce Swedish text
  for summaries/insights while keeping keys stable (English for code).
- Validation: after LLM returns JSON we do `CallLLMOutput.model_validate(...)` so any
  drift is caught early (instead of silent bad data in reports).
- European integrity: The schema itself documents that this data may have been
  produced by sending PII-laden transcripts to OpenRouter/Mistral. Consumers of the
  report (dashboard, API) can surface "LLM-enhanced (external)" badges.

These models are the contract between the remote LLM and our local hybrid pipeline.
They are intentionally additive – the local fast path (sentiment, trajectory heuristics,
role, insights) remains the base; Mistral only enriches/overrides complex fields.

See UTVECKLINGSPLAN_Mistral_OpenRouter_LLM_Integration.md Task 3.1.3 and bilaga for
the expected top-level shape.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetricStatus = Literal["measured", "not_applicable", "not_evaluable"]


class MetricEvidenceRef(BaseModel):
    """Structured turn/word provenance ref for local metrics without raw transcript copies."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str
    role: Literal["agent", "customer", "unknown"] = "unknown"
    segment_indices: list[int] = Field(default_factory=list)
    word_refs: list[dict[str, int]] = Field(default_factory=list)
    start: float | None = None
    end: float | None = None
    timing_source: Literal["word_timestamps", "segment_fallback", "missing"] = "missing"
    speaker_source: str | None = None
    overlap: bool = False


class MeasuredMetric(BaseModel):
    """Common metric contract carrying explicit availability, unit, denominator, and refs."""

    model_config = ConfigDict(extra="forbid")

    value: float | int | None = None
    unit: str
    status: MetricStatus
    reason: str | None = None
    opportunities: int | None = Field(default=None, ge=0)
    observations: int = Field(default=0, ge=0)
    evidence_refs: list[MetricEvidenceRef] = Field(default_factory=list)
    method_version: str = "metrics_v2"

    @model_validator(mode="after")
    def _validate_status_value_consistency(self) -> MeasuredMetric:
        if self.status == "measured" and self.value is None:
            raise ValueError("Metric with status='measured' must provide a non-None value")
        if self.status != "measured" and self.value is not None:
            raise ValueError("Metric with non-measured status must keep value=None")
        return self


class EvidenceSpan(BaseModel):
    """A concrete span of text (with optional speaker/timing) used as evidence for a claim.

    Shared contract across local analyzers (aspect, compliance) and LLM overrides.
    ``text`` is the quote; optional timing fields enable UI jump-to-segment.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="The exact quote or close paraphrase from the transcript.")
    speaker_role: str | None = Field(
        default=None, description="agent | customer | unknown (if known from role inference)"
    )
    turn_index: int | None = Field(
        default=None, description="0-based turn number in the conversation."
    )
    turn_id: str | None = Field(
        default=None,
        description="Verified turn identifier (e.g. 't2') matching the report turn view.",
    )
    segment_id: int | None = Field(
        default=None,
        description="0-based segment index in the transcript (alias of turn when 1:1).",
    )
    start: float | None = Field(default=None, description="Audio start time in seconds (if known).")
    end: float | None = Field(default=None, description="Audio end time in seconds (if known).")


class EmotionTrajectoryPoint(BaseModel):
    """Single point on the emotion/sentiment trajectory over the conversation."""

    model_config = ConfigDict(extra="forbid")

    turn: int = Field(..., ge=0, description="Turn index (customer or overall turns).")
    sentiment: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Aggregated sentiment score at this turn (-1=very negative ... +1).",
    )
    primary_emotion: str | None = Field(
        None, description="Dominant emotion label at this turn (frustration, ilska, etc)."
    )
    score: float = Field(
        0.0, ge=0.0, le=1.0, description="Confidence or intensity of the primary emotion."
    )


class Trajectory(BaseModel):
    """Holistic view of how the conversation developed (customer-focused for callcenter)."""

    model_config = ConfigDict(extra="forbid")

    points: list[EmotionTrajectoryPoint] = Field(
        default_factory=list, description="Time series of sentiment/emotion over turns."
    )
    customer_sentiment_slope: float = Field(
        0.0, description="Overall slope of customer sentiment (negative = deteriorating)."
    )
    escalation_events: list[str] = Field(
        default_factory=list,
        description="Descriptions of moments where frustration/escalation spiked (with evidence).",
    )
    summary: str = Field(
        ..., description="Concise Swedish narrative of the emotional arc and key turning points."
    )


class AspectItem(BaseModel):
    """A refined aspect (topic + sentiment) discovered or improved by holistic reasoning."""

    model_config = ConfigDict(extra="forbid")

    aspect: str = Field(
        ...,
        description="One of the callcenter aspects or a discovered sub-aspect, e.g. fakturering_pris, agent_attityd.",
    )
    sentiment: str = Field(..., description="negativ | neutral | positiv (after full context).")
    score: float = Field(0.7, ge=0.0, le=1.0)
    evidence: list[EvidenceSpan] = Field(
        default_factory=list, description="Concrete quotes that support this aspect judgment."
    )
    related_to: list[str] = Field(
        default_factory=list,
        description="Other aspects this one is causally or emotionally linked to.",
    )


class RootCause(BaseModel):
    """Root cause analysis – the real underlying problem, not just the surface complaint."""

    model_config = ConfigDict(extra="forbid")

    primary_cause: str = Field(..., description="Short Swedish description of the root cause.")
    contributing_factors: list[str] = Field(
        default_factory=list, description="Other factors that made the problem worse."
    )
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list, description="Key transcript parts that prove this is the root."
    )
    customer_unresolved: bool = Field(
        True, description="True if the customer's core need was not resolved by end of call."
    )


class ActionableSummary(BaseModel):
    """Structured, coachable output for QA / team leads."""

    model_config = ConfigDict(extra="forbid")

    problem: str = Field(..., description="What the customer actually experienced (Swedish).")
    resolution_attempts: list[str] = Field(
        default_factory=list, description="What the agent tried (or failed to try)."
    )
    final_customer_state: str = Field(
        ..., description="How the customer felt/left the conversation (frustrated, relieved, etc)."
    )
    recommendations_for_qa: list[str] = Field(
        default_factory=list,
        description="Concrete, actionable coaching points for the agent or process (e.g. 'Använd empatifraser tidigare').",
    )
    risk_level: str = Field(
        "medium", description="low | medium | high (escalation/compliance risk)."
    )


class CoachingEvidenceRef(BaseModel):
    """Server-verified turn/quote reference backing an LLM coaching recommendation."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1)
    role: Literal["agent", "customer", "unknown"] = "unknown"
    quote: str = Field(..., min_length=1)
    speaker_source: str | None = None
    start: float | None = None
    end: float | None = None
    timing_source: Literal["word_timestamps", "segment_fallback", "missing"] = "missing"
    segment_indices: list[int] = Field(default_factory=list)


class CoachingRecommendationV2(BaseModel):
    """Strict schema for new LLM coaching recommendations (PR 04 / AUD-22)."""

    model_config = ConfigDict(extra="forbid")

    category: str = Field(..., min_length=1)
    priority: Literal["high", "medium", "low"]
    observation: str = Field(..., min_length=1)
    evidence_refs: list[CoachingEvidenceRef] = Field(default_factory=list)
    reviewed_range: list[str] = Field(default_factory=list)
    alternative: str | None = None
    potential_impact: str | None = None
    exercise: str = Field(..., min_length=1)
    follow_up_metric: str = Field(..., min_length=1)
    source: Literal["llm", "rule", "human"] = "llm"
    review_status: Literal["pending", "accepted", "modified", "rejected"] = "pending"
    verified: bool = False
    verification_note: str | None = None
    recommendation: str | None = None

    @model_validator(mode="after")
    def _validate_required_fields(self) -> CoachingRecommendationV2:
        for field_name in ("category", "observation", "exercise", "follow_up_metric"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be non-empty")
            setattr(self, field_name, val.strip())
        if not self.evidence_refs and len(self.reviewed_range) != 2:
            raise ValueError(
                "CoachingRecommendationV2 requires at least one evidence_ref or a 2-turn reviewed_range"
            )
        return self


def adapt_historical_coaching_recommendation(raw: dict[str, Any]) -> dict[str, Any]:
    """Read adapter for historical pre-PR-04 coaching objects without marking them verified."""
    if not isinstance(raw, dict):
        return {
            "category": "legacy",
            "priority": "medium",
            "observation": "",
            "evidence_refs": [],
            "reviewed_range": [],
            "exercise": "",
            "follow_up_metric": "legacy_unverified",
            "source": "llm",
            "review_status": "pending",
            "verified": False,
            "legacy_unverified": True,
        }
    refs: list[dict[str, Any]] = []
    for sp in raw.get("evidence_spans") or []:
        if isinstance(sp, dict) and sp.get("text"):
            refs.append(
                {
                    "turn_id": sp.get("turn_id") or f"t{int(sp.get('turn_index') or 0) + 1}",
                    "role": sp.get("speaker_role")
                    if sp.get("speaker_role") in {"agent", "customer"}
                    else "unknown",
                    "quote": str(sp["text"]),
                    "start": sp.get("start"),
                    "end": sp.get("end"),
                    "timing_source": "segment_fallback"
                    if sp.get("start") is not None
                    else "missing",
                    "segment_indices": (
                        [int(sp["segment_id"])] if isinstance(sp.get("segment_id"), int) else []
                    ),
                }
            )
    return {
        "category": str(raw.get("category") or "general"),
        "priority": (
            raw["priority"] if raw.get("priority") in {"high", "medium", "low"} else "medium"
        ),
        "observation": str(raw.get("observation") or raw.get("recommendation") or ""),
        "evidence_refs": refs if refs else list(raw.get("evidence_refs") or []),
        "reviewed_range": list(raw.get("reviewed_range") or []),
        "alternative": raw.get("alternative"),
        "potential_impact": raw.get("potential_impact"),
        "exercise": str(raw.get("exercise") or raw.get("recommendation") or ""),
        "follow_up_metric": str(raw.get("follow_up_metric") or "legacy_unverified"),
        "source": "llm",
        "review_status": "pending",
        "verified": False,
        "legacy_unverified": True,
        "recommendation": raw.get("recommendation"),
    }


def adapt_historical_call_llm_output(data: dict[str, Any]) -> dict[str, Any]:
    """Read legacy stored CallLLMOutput dicts safely without claiming PR 04 verification."""
    if not isinstance(data, dict):
        return {}
    copied = dict(data)
    assess = copied.get("agent_assessment")
    if isinstance(assess, dict):
        assess_copy = dict(assess)
        raw_recs = assess_copy.get("specific_coaching_recommendations")
        if isinstance(raw_recs, list):
            adapted_recs: list[dict[str, Any]] = []
            for rec in raw_recs:
                if isinstance(rec, dict) and rec.get("verified") is True and rec.get("observation"):
                    adapted_recs.append(dict(rec))
                elif isinstance(rec, dict):
                    adapted_recs.append(adapt_historical_coaching_recommendation(rec))
            assess_copy["specific_coaching_recommendations"] = adapted_recs
        copied["agent_assessment"] = assess_copy
    return copied


class AgentAssessment(BaseModel):
    """Assessment of the agent's performance with verified coaching evidence (Fas 4.1 + PR 04)."""

    model_config = ConfigDict(extra="forbid")

    empathy_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="How well the agent showed understanding and de-escalated (0-1).",
    )
    compliance_flags: list[str] = Field(
        default_factory=list,
        description="Script/process violations or missed opportunities detected.",
    )
    strengths: list[str] = Field(
        default_factory=list, description="Positive behaviours worth reinforcing."
    )
    weaknesses: list[str] = Field(
        default_factory=list, description="Areas for improvement (specific, not generic)."
    )
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list,
        description="Exact turns/phrases that justify the empathy score and flags.",
    )
    specific_coaching_recommendations: list[CoachingRecommendationV2] = Field(
        default_factory=list,
        description="Strict verified coaching recommendations (CoachingRecommendationV2).",
    )
    rejected_recommendations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Reason-coded entries for rejected LLM recommendations without raw quotes.",
    )
    validation_method_version: str = "llm_evidence_v2"
    overall_assessment: str | None = Field(
        None, description="Concise Swedish overall judgment suitable for coach review."
    )


class OverrideProvenance(BaseModel):
    """Audit record when an LLM field supersedes a local analyzer signal."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(..., description="Result key overridden, e.g. agent_assessment, trajectory.")
    local_source: str | None = Field(
        None, description="Local analyzer or result key that was superseded."
    )
    reason: str = Field(
        ...,
        description="Why the LLM override was applied (e.g. deep_path_holistic, ccp_passed).",
    )
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list, description="Spans justifying the override decision."
    )
    channel_diversity_ok: bool = Field(
        True,
        description="False if local and LLM channels share the same lexical failure mode.",
    )
    notes: str | None = Field(None, description="Optional diversity / policy notes.")


class EnrichmentEvidenceRef(BaseModel):
    """Permissive evidence ref model for optional holistic enrichments; verified server-side."""

    model_config = ConfigDict(extra="allow")

    turn_id: str | None = None
    role: str | None = None
    quote: str | None = None


class ConversationControlLLMEnrichment(BaseModel):
    """Optional holistic LLM enrichment for `conversation_control` (PR 07)."""

    dimension_notes: list[str] = Field(
        default_factory=list,
        description="Optional qualitative coaching notes on call steering & progression.",
    )
    evidence_refs: list[EnrichmentEvidenceRef] = Field(
        default_factory=list,
        description="Turn/quote references checked deterministically by the server.",
    )
    suppress_repeated_question_review: bool = Field(
        False,
        description="Advisory flag only; deterministic loop guardrails remain authoritative.",
    )


class CallClosureLLMEnrichment(BaseModel):
    """Optional holistic LLM enrichment for `call_closure` (PR 07)."""

    summary_note: str | None = Field(
        None,
        description="Optional qualitative summary of closure or handover quality.",
    )
    resolution_status_suggestion: (
        Literal[
            "confirmed_resolved",
            "agent_reported",
            "partially_resolved",
            "pending",
            "unresolved",
            "not_evaluable",
        ]
        | None
    ) = Field(
        None,
        description="Advisory suggestion; cannot override open-need or ending invariants.",
    )
    normal_closing_suggestion: (
        Literal["passed", "failed", "not_applicable", "not_evaluable"] | None
    ) = Field(
        None,
        description="Advisory suggestion; cannot override non-evaluable/handover states.",
    )
    evidence_refs: list[EnrichmentEvidenceRef] = Field(
        default_factory=list,
        description="Turn/quote references checked deterministically by the server.",
    )


class CallLLMOutput(BaseModel):
    """Top-level structured response from Mistral for a full callcenter conversation.

    This is what gets validated after the LLM returns JSON and what is later merged
    into CallAnalysisReport.results["llm"] (or similar) in the hybrid pipeline.
    """

    model_config = ConfigDict(extra="forbid")

    trajectory: Trajectory | None = Field(
        None, description="Full conversation trajectory + escalation narrative."
    )
    refined_aspects: list[AspectItem] = Field(
        default_factory=list, description="Aspects with cross-turn context and evidence."
    )
    root_cause: RootCause | None = Field(None, description="Deep root cause + unresolved status.")
    actionable_summary: ActionableSummary | None = Field(
        None, description="QA-ready problem + recommendations."
    )
    agent_assessment: AgentAssessment | None = Field(
        None, description="Agent performance with auditable evidence."
    )
    emotion_trajectory: list[EmotionTrajectoryPoint] = Field(
        default_factory=list, description="Granular emotion points (can feed plots)."
    )
    override_provenance: list[OverrideProvenance] = Field(
        default_factory=list,
        description="Audit trail of local→LLM supersessions (populated by pipeline merge).",
    )
    conversation_control_enrichment: ConversationControlLLMEnrichment | None = Field(
        None,
        description="Optional opt-in enrichment for conversation_control (PR 07).",
    )
    call_closure_enrichment: CallClosureLLMEnrichment | None = Field(
        None,
        description="Optional opt-in enrichment for call_closure (PR 07).",
    )

    meta: dict[str, Any] = Field(
        default_factory=dict,
        description="Model used, tokens, cost_usd, latency, cached flag, etc. (populated by client).",
    )

    # Convenience: the raw model name for quick checks
    @property
    def model_used(self) -> str | None:
        return self.meta.get("model")


# For convenience when building the json_schema for the client
LLM_OUTPUT_JSON_SCHEMA = CallLLMOutput.model_json_schema()


# =============================================================================
# Groq Cloud model registry (June 2026, verified via live API probe)
# =============================================================================

GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"

# fmt: off
GROQ_MODELS: dict[str, dict[str, object]] = {
    # --- Llama family ---
    "llama-3.1-8b-instant": {
        "context_window": 131072,
        "owner": "Meta",
        "pricing_in": 0.05,
        "pricing_out": 0.08,
        "pricing_cached": 0.025,
        "capabilities": ["json_mode", "tools"],
        "tps_approx": 840,
        "tier": "free",
        "description": "Fastest/cheapest Llama. Best for bulk/streaming dev use. ~840 tps.",
    },
    "llama-3.3-70b-versatile": {
        "context_window": 131072,
        "owner": "Meta",
        "pricing_in": 0.59,
        "pricing_out": 0.79,
        "pricing_cached": 0.295,
        "capabilities": ["json_mode", "tools"],
        "tps_approx": 275,
        "tier": "dev",
        "description": "Flagship Llama 3.3. Best quality-for-price on Groq.",
    },
    "meta-llama/llama-4-scout-17b-16e-instruct": {
        "context_window": 131072,
        "owner": "Meta",
        "pricing_in": 0.11,
        "pricing_out": 0.34,
        "pricing_cached": 0.055,
        "capabilities": ["json_mode", "tools", "vision"],
        "tps_approx": 300,
        "tier": "dev",
        "description": "Llama 4 Scout. MoE (17B active/109B total). Vision + tools.",
    },
    # --- GPT-OSS family (OpenAI open-source models) ---
    "openai/gpt-oss-20b": {
        "context_window": 131072,
        "owner": "OpenAI",
        "pricing_in": 0.075,
        "pricing_out": 0.30,
        "pricing_cached": 0.0375,
        "capabilities": ["json_schema_strict", "json_mode", "tools", "reasoning"],
        "tps_approx": 1000,
        "tier": "dev",
        "description": "OpenAI OSS 20B. Strict json_schema + reasoning. Great for structured analysis. ~1000 tps.",
    },
    "openai/gpt-oss-120b": {
        "context_window": 131072,
        "owner": "OpenAI",
        "pricing_in": 0.15,
        "pricing_out": 0.60,
        "pricing_cached": 0.075,
        "capabilities": ["json_schema_strict", "json_mode", "tools", "reasoning"],
        "tps_approx": 500,
        "tier": "dev",
        "description": "OpenAI OSS 120B. Large model with strict schema. ~500 tps.",
    },
    "openai/gpt-oss-safeguard-20b": {
        "context_window": 131072,
        "owner": "OpenAI",
        "pricing_in": 0.075,
        "pricing_out": 0.30,
        "pricing_cached": 0.0375,
        "capabilities": ["json_mode", "safety"],
        "tps_approx": 1000,
        "tier": "dev",
        "description": "GPT-OSS 20B safety variant. Content moderation + analysis.",
    },
    # --- Qwen family ---
    "qwen/qwen3-32b": {
        "context_window": 131072,
        "owner": "Alibaba",
        "pricing_in": 0.29,
        "pricing_out": 0.59,
        "pricing_cached": 0.145,
        "capabilities": ["json_mode", "tools", "reasoning"],
        "tps_approx": 200,
        "tier": "dev",
        "description": "Qwen3 32B. Strong reasoning + tools. Good balance.",
    },
    "qwen/qwen3.6-27b": {
        "context_window": 131072,
        "owner": "Alibaba",
        "pricing_in": 0.60,
        "pricing_out": 3.00,
        "pricing_cached": 0.30,
        "capabilities": ["json_mode", "tools", "vision"],
        "tps_approx": 150,
        "tier": "dev",
        "description": "Qwen3.6 27B. Vision + text. Higher output pricing.",
    },
    # --- Groq compound (agentic, free/preview) ---
    "groq/compound": {
        "context_window": 131072,
        "owner": "Groq",
        "pricing_in": 0.0,
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["json_mode", "tools", "agentic"],
        "tps_approx": 200,
        "tier": "free",
        "description": "Groq Compound. Agentic routing model. Free/preview.",
    },
    "groq/compound-mini": {
        "context_window": 131072,
        "owner": "Groq",
        "pricing_in": 0.0,
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["json_mode", "tools", "agentic"],
        "tps_approx": 400,
        "tier": "free",
        "description": "Groq Compound Mini. Smaller/faster agentic routing.",
    },
    # --- Whisper (ASR) ---
    "whisper-large-v3": {
        "context_window": 0,  # audio model
        "owner": "OpenAI",
        "pricing_in": 0.111,  # per audio-hour
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["asr"],
        "tps_approx": 217,  # 217x realtime
        "tier": "dev",
        "description": "Whisper Large v3 via Groq. 217× realtime. $0.111 per audio-hour.",
    },
    "whisper-large-v3-turbo": {
        "context_window": 0,  # audio model
        "owner": "OpenAI",
        "pricing_in": 0.04,  # per audio-hour (89% cheaper than OpenAI)
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["asr"],
        "tps_approx": 228,  # 228x realtime
        "tier": "dev",
        "description": "Whisper Large v3 Turbo via Groq. 228× realtime. $0.04/hr (89% cheaper than OpenAI).",
    },
    # --- TTS ---
    "canopylabs/orpheus-v1-english": {
        "context_window": 0,  # TTS model
        "owner": "Canopy Labs",
        "pricing_in": 22.0,  # per 1M input chars
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["tts"],
        "tps_approx": 0,
        "tier": "dev",
        "description": "Orpheus TTS (English). $22/1M input chars.",
    },
    "canopylabs/orpheus-arabic-saudi": {
        "context_window": 0,  # TTS model
        "owner": "Canopy Labs",
        "pricing_in": 40.0,  # per 1M input chars
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["tts"],
        "tps_approx": 0,
        "tier": "dev",
        "description": "Orpheus TTS (Arabic/Saudi). $40/1M input chars.",
    },
    # --- Safety ---
    "meta-llama/llama-prompt-guard-2-22m": {
        "context_window": 4096,
        "owner": "Meta",
        "pricing_in": 0.0,
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["safety"],
        "tps_approx": 2000,
        "tier": "free",
        "description": "Llama Prompt Guard 2 (22M). Content safety classification.",
    },
    "meta-llama/llama-prompt-guard-2-86m": {
        "context_window": 4096,
        "owner": "Meta",
        "pricing_in": 0.0,
        "pricing_out": 0.0,
        "pricing_cached": 0.0,
        "capabilities": ["safety"],
        "tps_approx": 1500,
        "tier": "free",
        "description": "Llama Prompt Guard 2 (86M). Content safety classification.",
    },
    # --- Arabic ---
    "allam-2-7b": {
        "context_window": 4096,
        "owner": "SDAIA",
        "pricing_in": 0.05,
        "pricing_out": 0.08,
        "pricing_cached": 0.025,
        "capabilities": ["json_mode"],
        "tps_approx": 500,
        "tier": "free",
        "description": "Allam 2 7B. Arabic-focused LLM. 4K context.",
    },
}
# fmt: on

# Fallback chain (configurable): cheapest → powerful → strict schema
GROQ_FALLBACK_CHAIN = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
]

# Production recommended defaults per use case
GROQ_PROD_MODELS = {
    "default": "llama-3.1-8b-instant",
    "strict_schema": "openai/gpt-oss-20b",
    "complex": "llama-3.3-70b-versatile",
    "fastest": "llama-3.1-8b-instant",
}


# =============================================================================
# Fas 4.1+ : Agent / Customer metrics (local + hybrid) - Pydantic for merging into CallAnalysisReport
# =============================================================================


class AgentMetrics(BaseModel):
    """Quantitative agent performance signals derived locally (Fas 4.1.1 + PR 02 metrics_v2).

    Unmeasured or non-applicable metrics MUST remain ``None`` rather than using
    fabricated fallback numbers such as 0.4 or 0.5.
    """

    model_config = ConfigDict(extra="forbid")

    talk_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Agent's share of total speaking time in call (0-1).",
    )
    talk_listen_ratio: float | None = Field(
        default=None,
        ge=0.0,
        description="Agent talk time divided by customer talk time (>1 = agent dominates airtime).",
    )
    question_density: float | None = Field(
        default=None, ge=0.0, description="Questions asked by agent per agent turn."
    )
    question_count: int | None = Field(
        default=None, ge=0, description="Distinct agent question acts across verified agent turns."
    )
    lexical_formality: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Heuristic score for professional Swedish service language (higher = more formal/polite).",
    )
    sentiment_variance: float | None = Field(
        default=None,
        ge=0.0,
        description="Variance in agent's sentiment tone across their turns (high = inconsistent).",
    )
    intervention_count: int | None = Field(
        default=None,
        ge=0,
        description="Potential disruptive agent interruptions supported by overlap + discourse cue.",
    )
    empathy_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Local rule-based empathy signal (0-1), or None when not_applicable/not_evaluable.",
    )
    de_escalation_effectiveness: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Local measure of recovery in customer sentiment after negative moments.",
    )
    compliance_flags: list[str] = Field(
        default_factory=list,
        description="Rule-detected issues e.g. 'missing_greeting', 'no_empathy_on_frustration'.",
    )
    num_agent_turns: int = Field(default=0, ge=0)
    num_customer_turns: int = Field(default=0, ge=0)
    total_talk_time_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Total union duration of timed turns (excluding missing timing).",
    )
    status: MetricStatus = "not_evaluable"
    status_reason: str | None = None
    overlap_seconds: float | None = Field(default=None, ge=0.0)
    positive_pause_count: int | None = Field(default=None, ge=0)
    overlap_review_needed: bool = False
    unknown_role_time_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    timing_status: Literal["measured", "partial", "missing"] = "missing"
    metrics_v2: dict[str, MeasuredMetric] = Field(default_factory=dict)
    method_version: str = "agent_metrics_v2"


# =============================================================================
# Fas 4.3: Aggregated insights models (Pydantic, mergable into report or separate aggregate output)
# =============================================================================


class HotTopic(BaseModel):
    """A hot topic aggregated across multiple calls (Fas 4.3.1)."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., description="Key e.g. 'fakturering_pris', 'leverans', 'agent_attityd'")
    volume: int = Field(..., ge=0, description="Number of calls mentioning this topic")
    avg_sentiment: float = Field(..., ge=-1.0, le=1.0)
    trend: str = Field("stable", description="up | down | stable (based on time or volume change)")
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list, description="Concrete quotes from representative calls."
    )
    sample_quotes: list[str] = Field(default_factory=list)
    llm_summary: str | None = Field(
        None, description="Optional nuanced description generated via Mistral (when available)."
    )


class AggregatedInsights(BaseModel):
    """Output from InsightsAggregator. Can be stored separately or attached to batch results."""

    model_config = ConfigDict(extra="forbid")

    hot_topics: list[HotTopic] = Field(
        default_factory=list, description="Top hot topics with volume, sentiment, trend, evidence"
    )
    sentiment_trends: dict[str, Any] = Field(
        default_factory=dict,
        description="Overall sentiment slope, buckets over time, per topic trends",
    )
    root_cause_clusters: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Clustered root causes (with size, representative evidence)",
    )
    top_agent_issues: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Issues per agent or team (from agent_performance + assessments)",
    )
    meta: dict[str, Any] = Field(
        default_factory=dict,
        description="num_calls, time_window, generated_at, llm_used_for_descriptions, embedding_model etc.",
    )


# =============================================================================
# Fas 4.4.1: PII Redaction Log (structured, evidence-based, for audit + results merge)
# =============================================================================


class PiiRedactionEvent(BaseModel):
    """A single PII redaction event (for logging and audit)."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(
        ..., description="personnummer | email | phone | credit_card | address | name | other"
    )
    original: str | None = Field(
        default=None,
        exclude=True,
        description="Legacy optional field; excluded from serialization so raw PII is never exposed.",
    )
    replacement: str = Field(..., description="The token used, e.g. [REDACTED_PNR]")
    segment_index: int | None = Field(None, description="Index in the segment list.")
    char_start: int | None = Field(None)
    char_end: int | None = Field(None)


class PiiRedactionLog(BaseModel):
    """Structured log of all PII redactions performed on a call (early pipeline, Fas 4.4.1).

    Attached to CallAnalysisReport.results["pii_redaction"] when applied.
    Allows QA/audit to know exactly what was masked without exposing the PII.
    """

    model_config = ConfigDict(extra="forbid")

    events: list[PiiRedactionEvent] = Field(default_factory=list)
    total_redacted: int = Field(0, description="Total number of PII items redacted.")
    types_redacted: list[str] = Field(
        default_factory=list, description="Unique types found (e.g. ['personnummer', 'email'])."
    )
    applied_to_local: bool = Field(
        True,
        description="Whether redaction affected local analyzers (sentiment, role, etc) and not only LLM.",
    )
    profile: str = "default"
    error: str | None = Field(
        default=None,
        description="Set when redaction was required but failed. Downstream LLM steps MUST "
        "skip when this is non-None to avoid leaking unredacted PII (GDPR safety).",
    )
    timestamp: str = Field(
        default_factory=lambda: (
            __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        )
    )


# =============================================================================
# Fas 4.4.2: Alerting models (Pydantic, evidence-based, mergable into results["alerts"])
# =============================================================================


class Alert(BaseModel):
    """A triggered alert (Fas 4.4.2). Actionable with evidence."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(
        ..., description="Identifier for the rule that triggered, e.g. 'high_escalation_risk'"
    )
    severity: str = Field("medium", description="low | medium | high | critical")
    message: str = Field(..., description="Human readable Swedish description of the alert.")
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list, description="Concrete transcript parts that caused the alert."
    )
    triggered_values: dict[str, Any] = Field(
        default_factory=dict,
        description="The values that matched the rule, e.g. {'customer_sentiment': -0.8, 'escalation_risk': 0.7}",
    )
    recommended_actions: list[str] = Field(
        default_factory=list,
        description="Actionable next steps, e.g. ['flag_supervisor', 'create_coaching_task:empathy', 'notify_webhook']",
    )
    source: str = Field("per_call", description="per_call | aggregator_trend | batch")


class AlertSummary(BaseModel):
    """Summary of alerts for a call or batch."""

    model_config = ConfigDict(extra="forbid")

    alerts: list[Alert] = Field(default_factory=list)
    highest_severity: str = "none"
    total: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)


class CustomerMetrics(BaseModel):
    """Customer-side signals (symmetric to agent for context in coaching)."""

    model_config = ConfigDict(extra="forbid")

    talk_ratio: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Customer's share of total speaking time."
    )
    sentiment_slope: float | None = Field(
        default=None,
        description="Last minus first valid customer polarity (-2 to +2). Requires two observations.",
    )
    sentiment_observations: int = Field(
        default=0, ge=0, description="Valid customer sentiment turns."
    )
    frustration_peaks: int = Field(
        default=0, ge=0, description="Number of high-negativity spikes detected."
    )
    question_count: int | None = Field(default=None, ge=0)
    resolution_indicators: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Signals of resolution (1.0=confirmed_resolved, 0.5=partially_resolved, 0.0=unresolved/pending/agent_reported, None=not_evaluable).",
    )
    resolution_status: Literal[
        "confirmed_resolved",
        "agent_reported",
        "partially_resolved",
        "pending",
        "unresolved",
        "not_evaluable",
    ] = "not_evaluable"
    resolution_confirmed: bool = False
    closure_status: Literal["passed", "failed", "not_applicable", "not_evaluable"] = "not_evaluable"
    ending_type: Literal[
        "normal",
        "recording_cut",
        "dropped_call",
        "handover",
        "missing_ending",
    ] = "normal"
    pending_owner: bool | None = None
    pending_timeframe: bool | None = None
    customer_recovery: bool | None = None
    method_version: str = "closure_resolution_v2"
    metrics_v2: dict[str, MeasuredMetric] = Field(default_factory=dict)


class CallAgentPerformance(BaseModel):
    """Per-call structured output from the agent_performance engine.

    This is what gets .model_dump()'ed and stored in CallAnalysisReport.results["agent_performance"]
    (and can be merged/compared with llm["agent_assessment"]).
    Actionable for supervisors immediately.
    """

    model_config = ConfigDict(extra="forbid")

    agent: AgentMetrics
    customer: CustomerMetrics
    # Lightweight local (rule) hints before/without LLM
    local_coaching_hints: list[str] = Field(
        default_factory=list,
        description="Immediate rule-based suggestions (e.g. 'Agent bör hälsa tidigare').",
    )
    evidence_summary: str | None = Field(
        None, description="Short Swedish summary of key metric drivers."
    )


# =============================================================================
# Fas 4.5: LLM-Judge for low-confidence segments (Task A.1)
# =============================================================================


class LLMJudgeVerdict(BaseModel):
    """Verdict from LLM-judge on a single segment with low confidence."""

    model_config = ConfigDict(extra="forbid")

    segment_index: int = Field(..., ge=0, description="Index of the segment in the conversation.")
    original_sentiment: str = Field(
        ..., description="positive/negative/neutral from local sentiment"
    )
    original_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Original confidence score (0-1)"
    )
    judge_label: str = Field(..., description="positive/negative/neutral from LLM judge")
    judge_confidence: float = Field(..., ge=0.0, le=1.0, description="LLM judge confidence (0-1)")
    reasoning: str = Field(
        ..., min_length=1, description="1-2 sentences in Swedish explaining the judgment"
    )
    model: str = Field(..., description="Model identifier e.g. llama-3.1-8b-instant")
    cost_usd: float = Field(0.0, ge=0.0, description="Cost in USD for this judgment")
    latency_ms: int = Field(0, ge=0, description="Latency in milliseconds for the LLM call")


class LLMJudgeResult(BaseModel):
    """Aggregated LLM-judge result for a conversation."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[LLMJudgeVerdict] = Field(
        default_factory=list, description="Individual verdicts for low-confidence segments"
    )
    triggered_segments: int = Field(0, ge=0, description="How many segments were sent to LLM judge")
    skipped_segments: int = Field(
        0, ge=0, description="How many segments were above confidence threshold"
    )
    total_cost_usd: float = Field(0.0, ge=0.0, description="Total cost across all judgments")
    budget_exceeded: bool = Field(
        False, description="True if budget limit stopped further LLM calls"
    )
    fallback_used: bool = Field(
        False, description="True if LLM failed and local heuristic fallback was used"
    )
