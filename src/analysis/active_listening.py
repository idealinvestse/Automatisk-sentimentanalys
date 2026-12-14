"""Active Listening Behavior Analyzer.

Detects good and poor listening behaviors:
- Backchannels and acknowledgments ("mm", "ja", "okej", "förstår")
- Potential interruptions (time overlap between speakers)
- Paraphrasing / confirmation
- Talk/listen balance

Helps coach agents on empathy and de-escalation skills.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ..agent_performance import compute_talk_ratios, compute_turn_timing_dynamics
from ..core.models import AnalysisContext
from ..core.word_turns import build_verified_turn_view
from .base import Analyzer
from .registry import register_analyzer

logger = logging.getLogger(__name__)

_BACKCHANNEL_RE = re.compile(
    r"\b(?:mm+|mhm|aha|jaha|ja|okej|ok|precis|just\s+det|absolut|jag\s+förstår|förstår|jag\s+hör)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:inte|ej|aldrig)\b", re.IGNORECASE)
_METHOD_VERSION = "active_listening_v2"


def _is_verified_backchannel(turn: dict[str, Any]) -> bool:
    """Detect short, non-negated, non-interrogative backchannels on verified agent turns."""
    text = str(turn.get("text") or "").strip()
    if not text or "?" in text or _NEGATION_RE.search(text):
        return False
    if len(text.split()) > 6:
        return False
    t_start = turn.get("start")
    t_end = turn.get("end")
    if (
        turn.get("timing_source") != "missing"
        and t_start is not None
        and t_end is not None
        and (float(t_end) - float(t_start)) >= 3.0
    ):
        return False
    return bool(_BACKCHANNEL_RE.search(text))


@register_analyzer("active_listening")
class ActiveListeningBehaviorAnalyzer(Analyzer):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "active_listening"

    @property
    def requires(self) -> list[str]:
        return ["role"]

    def analyze(self, ctx: AnalysisContext) -> dict[str, Any]:
        segments = list(ctx.segments or [])
        if not segments:
            return {
                "listening_score": None,
                "backchannel_count": 0,
                "status": "not_evaluable",
                "reason": "empty_transcript",
                "speaker_balance": {},
                "events": [],
                "tips": [],
                "overlap_seconds": None,
                "review_overlap": False,
                "automatic_penalty": False,
                "positive_pause_count": None,
                "interventions": None,
                "timing_status": "missing",
                "unknown_role_time_ratio": None,
                "method_version": _METHOD_VERSION,
            }

        role_res = (
            ctx.results.get("role")
            if hasattr(ctx, "results") and isinstance(ctx.results, dict)
            else None
        )
        raw_roles = role_res.get("roles", role_res) if isinstance(role_res, dict) else None
        role_map = raw_roles if isinstance(raw_roles, dict) else None

        turn_view = build_verified_turn_view(segments, role_map=role_map)
        turns = list(turn_view.get("turns") or [])
        agent_turns = [t for t in turns if t.get("effective_role") == "agent"]

        ratios = compute_talk_ratios(segments, role_map=role_map, view=turn_view)
        timing_dyn = compute_turn_timing_dynamics(segments, role_map=role_map, view=turn_view)

        balance: dict[str, float] = {}
        if ratios["agent_talk_ratio"] is not None:
            balance["agent"] = round(float(ratios["agent_talk_ratio"]) * 100.0, 1)
        if ratios["customer_talk_ratio"] is not None:
            balance["customer"] = round(float(ratios["customer_talk_ratio"]) * 100.0, 1)

        if not agent_turns:
            return {
                "listening_score": None,
                "backchannel_count": 0,
                "status": "not_evaluable",
                "reason": "no_identified_agent",
                "speaker_balance": balance,
                "events": [],
                "tips": [],
                "overlap_seconds": None,
                "review_overlap": False,
                "automatic_penalty": False,
                "positive_pause_count": None,
                "interventions": None,
                "timing_status": ratios["timing_status"],
                "unknown_role_time_ratio": ratios["unknown_role_time_ratio"],
                "method_version": _METHOD_VERSION,
            }

        backchannel_count = 0
        backchannel_events: list[dict[str, Any]] = []
        for turn in agent_turns:
            if _is_verified_backchannel(turn):
                backchannel_count += 1
                backchannel_events.append(
                    {
                        "type": "backchannel",
                        "turn_id": turn.get("turn_id"),
                        "speaker": turn.get("speaker"),
                        "role": "agent",
                        "time": turn.get("start"),
                        "timing_source": turn.get("timing_source"),
                    }
                )

        events = (backchannel_events + list(timing_dyn.get("events") or []))[:20]
        listening_score = round(min(100.0, 50.0 + backchannel_count * 4.0), 1)
        tips: list[str] = []
        if listening_score < 60:
            tips.append("Uppmuntra fler korta bekräftande lyssnarsvar (t.ex. 'mm', 'jag förstår').")
        if (timing_dyn.get("interventions") or 0) > 0:
            tips.append("Undvik störande avbrott när kunden talar.")

        return {
            "listening_score": listening_score,
            "backchannel_count": backchannel_count,
            "status": "measured",
            "reason": None,
            "speaker_balance": balance,
            "events": events,
            "tips": tips,
            "overlap_seconds": timing_dyn["overlap_s"],
            "review_overlap": bool(timing_dyn["review_overlap"]),
            "automatic_penalty": False,
            "positive_pause_count": timing_dyn["positive_pause_count"],
            "interventions": timing_dyn["interventions"],
            "timing_status": ratios["timing_status"],
            "unknown_role_time_ratio": ratios["unknown_role_time_ratio"],
            "method_version": _METHOD_VERSION,
        }
