"""Conversation Control Analyzer (PR 07).

Evaluates 7 call-steering & conversation-control coaching dimensions across
speaker-verified turns with per-need ID tracking (`need_1`..`need_k`),
ordered phase timeline (`returned_to_earlier_phase`), repeated-question
regression detection, and conservative completeness gates.

Registered strictly behind the opt-in ``coaching_support_v2`` profile (or
explicit optional analyzer selection) so existing ``callcenter``/``support``
outputs remain unchanged.
"""

from __future__ import annotations

from typing import Any

from ..core.conversation_control import analyze_conversation_control
from ..core.models import AnalysisContext
from .base import Analyzer
from .registry import register_analyzer


def _read_props(seg: Any) -> dict[str, Any] | None:
    """Return ``properties`` dict from a dict- or Segment-like item."""
    props = seg.get("properties") if isinstance(seg, dict) else getattr(seg, "properties", None)
    return props if isinstance(props, dict) else None


def extract_control_inputs(ctx: AnalysisContext) -> dict[str, Any]:
    """Extract normalized inputs for control and closure analyzers from context."""
    segments = list(ctx.segments or [])
    results = ctx.results if isinstance(getattr(ctx, "results", None), dict) else {}

    role_res = results.get("role")
    raw_roles = role_res.get("roles", role_res) if isinstance(role_res, dict) else None
    role_map = raw_roles if isinstance(raw_roles, dict) else None

    raw_sent = results.get("sentiment")
    if isinstance(raw_sent, list):
        sentiment_results: list[dict[str, Any]] | None = raw_sent
    elif isinstance(raw_sent, dict) and isinstance(raw_sent.get("segments"), list):
        sentiment_results = raw_sent.get("segments")
    else:
        sentiment_results = None

    raw_partial = results.get("partial")
    partial_meta = raw_partial if isinstance(raw_partial, dict) else None

    raw_al = results.get("active_listening")
    active_listening = raw_al if isinstance(raw_al, dict) else None

    first_props = _read_props(segments[0]) if segments else None
    last_props = _read_props(segments[-1]) if segments else None

    missing_opening: bool | None = None
    if isinstance(first_props, dict):
        if "missing_opening" in first_props:
            missing_opening = bool(first_props.get("missing_opening"))
        elif first_props.get("call_opening") == "missing_opening":
            missing_opening = True

    call_ending: str | None = None
    if isinstance(last_props, dict):
        for key in ("call_ending", "ending", "ending_type"):
            val = last_props.get(key)
            if isinstance(val, str) and val.strip():
                call_ending = val.strip()
                break

    return {
        "segments": segments,
        "results": results,
        "role_map": role_map,
        "sentiment_results": sentiment_results,
        "partial_meta": partial_meta,
        "active_listening": active_listening,
        "missing_opening": missing_opening,
        "call_ending": call_ending,
    }


@register_analyzer("conversation_control")
class ConversationControlAnalyzer(Analyzer):
    """Registered analyzer for 7-dimension call-steering & need tracking."""

    @property
    def name(self) -> str:
        return "conversation_control"

    @property
    def requires(self) -> list[str]:
        return ["role"]

    def analyze(self, ctx: AnalysisContext) -> dict[str, Any]:
        """Run deterministic conversation control evaluation over verified turns."""
        inputs = extract_control_inputs(ctx)
        return analyze_conversation_control(
            inputs["segments"],
            role_map=inputs["role_map"],
            sentiment_results=inputs["sentiment_results"],
            partial_meta=inputs["partial_meta"],
            call_ending=inputs["call_ending"],
            active_listening=inputs["active_listening"],
            missing_opening=inputs["missing_opening"],
        )


__all__ = ["ConversationControlAnalyzer", "extract_control_inputs"]
