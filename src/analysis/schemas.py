"""Pydantic result schemas for analyzer outputs (opt-in, progressive strictness)."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

ValidationMode = Literal["off", "warn", "strict"]

_RESULT_SCHEMAS: dict[str, type[BaseModel]] = {}


def register_result_schema(analyzer_name: str, schema: type[BaseModel]) -> type[BaseModel]:
    """Decorator to associate a Pydantic schema with an analyzer result."""
    _RESULT_SCHEMAS[analyzer_name] = schema
    return schema


class AnalyzerResultRegistry:
    """Central registry of analyzer output schemas."""

    @classmethod
    def register(cls, analyzer_name: str, schema: type[BaseModel]) -> None:
        _RESULT_SCHEMAS[analyzer_name] = schema

    @classmethod
    def get(cls, analyzer_name: str) -> type[BaseModel] | None:
        return _RESULT_SCHEMAS.get(analyzer_name)

    @classmethod
    def registered_names(cls) -> list[str]:
        return sorted(_RESULT_SCHEMAS.keys())


def get_validation_mode() -> ValidationMode:
    raw = os.getenv("ANALYZER_VALIDATION_MODE", "warn").strip().lower()
    if raw in ("off", "warn", "strict"):
        return raw  # type: ignore[return-value]
    return "warn"


def validate_analyzer_result(
    analyzer_name: str,
    raw: Any,
    mode: ValidationMode | None = None,
) -> Any:
    """Validate analyzer output; warn or strict based on mode."""
    effective = mode or get_validation_mode()
    if effective == "off":
        return raw

    schema = AnalyzerResultRegistry.get(analyzer_name)
    if schema is None:
        return raw

    try:
        if isinstance(raw, BaseModel):
            return raw.model_dump()
        if isinstance(raw, list):
            validated_items = [schema.model_validate(item).model_dump() for item in raw]
            return validated_items
        validated = schema.model_validate(raw)
        return validated.model_dump()
    except ValidationError as exc:
        if effective == "strict":
            raise
        logger.warning("Result validation failed for '%s': %s", analyzer_name, exc)
        if isinstance(raw, dict):
            return {**raw, "_validation_warning": str(exc)}
        return raw


class EmpathyResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    overall_empathy: float = Field(ge=0, le=100)
    per_segment: list[dict[str, Any]] = Field(default_factory=list)
    coaching_tips: list[str] = Field(default_factory=list)


class CustomerEffortResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    overall_ces: float = Field(ge=0, le=100)
    per_segment: list[dict[str, Any]] = Field(default_factory=list)
    coaching_tips: list[str] = Field(default_factory=list)


class ComplianceRiskResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    overall_risk_level: Literal["low", "medium", "high"]
    flagged_segments: list[dict[str, Any]] = Field(default_factory=list)
    recommendation: str = ""


class ResolutionProbabilityResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    resolution_probability: float | None = Field(default=None, ge=0, le=100)
    experimental_probability: float | None = Field(default=None, ge=0, le=100)
    experimental_method_version: str = "experimental_heuristic_v1"
    calibrated: bool = False
    is_verified_fcr: bool = False
    resolution_status: str = "not_evaluable"
    closure_status: str = "not_evaluable"
    ending_type: str = "normal"
    customer_recovery: bool | None = None
    customer_observations: int = Field(default=0, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=100)
    recommended_action: str = ""


class ActionableCoachingResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    coaching_insights: list[dict[str, Any]] = Field(default_factory=list)
    insight_count: int = Field(ge=0)


class NegationSegmentResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    has_negation: bool
    negation_count: int = Field(ge=0)


class SentimentSegmentResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str
    score: float = 0.0


class EmotionSegmentResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    primary: str
    scores: dict[str, float] = Field(default_factory=dict)


class IntentSegmentResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    intent: str
    confidence: float = Field(ge=0, le=1)


class TrajectoryResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    customer_sentiment_slope: float
    escalation_events: int = Field(ge=0)
    sentiment_trend: list[float] = Field(default_factory=list)


class RoleResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    roles: dict[str, str] = Field(default_factory=dict)


class ActiveListeningSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    listening_score: float | None = Field(default=None, ge=0, le=100)
    backchannel_count: int = Field(default=0, ge=0)
    status: Literal["measured", "not_applicable", "not_evaluable"] = "not_evaluable"
    events: list[dict[str, Any]] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)


class ConversationControlSchema(BaseModel):
    """Typed output contract for ``conversation_control`` analyzer (PR 07)."""

    model_config = ConfigDict(extra="allow")

    method_version: str
    status: Literal["evaluated", "partial", "not_evaluable"]
    transcript_completeness: Literal["complete", "missing_opening", "partial_history"]
    ending_type: str
    has_verified_agent: bool
    needs: list[dict[str, Any]] = Field(default_factory=list)
    needs_count: int = Field(default=0, ge=0)
    open_needs_count: int = Field(default=0, ge=0)
    returned_to_earlier_phase: bool = False
    phase_timeline: list[dict[str, Any]] = Field(default_factory=list)
    repeated_question_review: bool = False
    progression_evidence: list[str] = Field(default_factory=list)
    dimensions: dict[str, Any] = Field(default_factory=dict)
    what_is_missing: list[str] = Field(default_factory=list)
    llm_enrichment: dict[str, Any] | None = None


class CallClosureSchema(BaseModel):
    """Typed output contract for ``call_closure`` analyzer (PR 07)."""

    model_config = ConfigDict(extra="allow")

    method_version: str
    status: Literal["evaluated", "partial", "not_evaluable"]
    transcript_completeness: Literal["complete", "missing_opening", "partial_history"]
    ending_type: str
    normal_closing_status: Literal["passed", "failed", "not_applicable", "not_evaluable"]
    closure_status: str
    closure_reason: str
    closing_penalty: bool = False
    resolution_status: Literal[
        "confirmed_resolved",
        "agent_reported",
        "partially_resolved",
        "pending",
        "unresolved",
        "not_evaluable",
    ]
    confirmed_resolved: bool = False
    needs_total: int = Field(default=0, ge=0)
    open_needs_count: int = Field(default=0, ge=0)
    open_need_ids: list[str] = Field(default_factory=list)
    needs_summary: list[dict[str, Any]] = Field(default_factory=list)
    ownership: dict[str, Any] = Field(default_factory=dict)
    handover_assessment: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)
    what_is_missing: list[str] = Field(default_factory=list)
    llm_enrichment: dict[str, Any] | None = None


def _register_builtin_schemas() -> None:
    AnalyzerResultRegistry.register("empathy", EmpathyResult)
    AnalyzerResultRegistry.register("customer_effort", CustomerEffortResult)
    AnalyzerResultRegistry.register("compliance_risk", ComplianceRiskResult)
    AnalyzerResultRegistry.register("resolution_probability", ResolutionProbabilityResult)
    AnalyzerResultRegistry.register("negation", NegationSegmentResult)
    AnalyzerResultRegistry.register("actionable_coaching", ActionableCoachingResult)
    AnalyzerResultRegistry.register("sentiment", SentimentSegmentResult)
    AnalyzerResultRegistry.register("emotion", EmotionSegmentResult)
    AnalyzerResultRegistry.register("intent", IntentSegmentResult)
    AnalyzerResultRegistry.register("trajectory", TrajectoryResult)
    AnalyzerResultRegistry.register("role", RoleResult)
    AnalyzerResultRegistry.register("active_listening", ActiveListeningSchema)
    AnalyzerResultRegistry.register("conversation_control", ConversationControlSchema)
    AnalyzerResultRegistry.register("call_closure", CallClosureSchema)


def get_typed_result(
    results: dict[str, Any],
    analyzer_name: str,
    schema: type[BaseModel] | None = None,
) -> BaseModel | None:
    """Parse a single analyzer result from report ``results`` dict."""
    raw = results.get(analyzer_name)
    if raw is None:
        return None
    model = schema or AnalyzerResultRegistry.get(analyzer_name)
    if model is None:
        return None
    try:
        return model.model_validate(raw)
    except ValidationError:
        return None


_register_builtin_schemas()
