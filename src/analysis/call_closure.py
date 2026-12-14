"""Call Closure Analyzer (PR 07).

Evaluates multi-need call closure (`confirmed_resolved` / `partially_resolved` /
`agent_reported_resolved` / `unresolved` / `not_evaluable`), normal closing vs.
separately evaluated handover quality, ownership/timeframe commitments, and
recording-cut / partial-history safeguards.

Registered behind the opt-in ``coaching_support_v2`` profile (or explicit
optional selection) so existing profiles preserve their contract.
"""

from __future__ import annotations

from typing import Any

from ..core.conversation_control import analyze_call_closure
from ..core.models import AnalysisContext
from .base import Analyzer
from .conversation_control import extract_control_inputs
from .registry import register_analyzer


@register_analyzer("call_closure")
class CallClosureAnalyzer(Analyzer):
    """Registered analyzer for multi-need call closure and handover evaluation."""

    @property
    def name(self) -> str:
        return "call_closure"

    @property
    def requires(self) -> list[str]:
        return ["role", "conversation_control"]

    def analyze(self, ctx: AnalysisContext) -> dict[str, Any]:
        """Evaluate call closure, enforcing open-need and ending invariants."""
        inputs = extract_control_inputs(ctx)
        control_res = inputs["results"].get("conversation_control")
        return analyze_call_closure(
            inputs["segments"],
            role_map=inputs["role_map"],
            control_result=control_res if isinstance(control_res, dict) else None,
            sentiment_results=inputs["sentiment_results"],
            partial_meta=inputs["partial_meta"],
            call_ending=inputs["call_ending"],
            missing_opening=inputs["missing_opening"],
        )


__all__ = ["CallClosureAnalyzer"]
