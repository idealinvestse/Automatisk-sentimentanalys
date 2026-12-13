"""Speaker Role Inference (Task 2.2) + extended features for Fas 4.1.1.

Extended with talk_ratio, lexical_formality, question_density, sentiment_variance (if avail),
intervention_count per the UTVECKLINGSPLAN_Fas4 v1.1.

Heuristics for the 4.1.1 features are delegated to the pure functions in agent_performance
(single source of truth, avoids duplication while satisfying the "utöka role_classifier" requirement).

Returns richer structure for downstream (agent_performance.py produces the authoritative
Pydantic AgentMetrics/CustomerMetrics/CallAgentPerformance). Backward compat for
role_map = results.get("role") (or role_res.get("roles")) is preserved.

Integration note: pipeline.py and mistral_analyzer.py now do:
    role_res = results.get("role") or {}
    role_map = role_res.get("roles", role_res) if isinstance(role_res, dict) else {}
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..core.models import AnalysisContext
from ..core.turns import speaker_role
from .base import Analyzer
from .registry import register_analyzer

logger = logging.getLogger(__name__)


# Delegate to shared pure heuristics in agent_performance (single source of truth for 4.1.1 features).
# This eliminates duplication while keeping role_classifier lightweight and early in the analyzer graph.
# Role still owns the basic speaker->role heuristic.
compute_talk_ratios: Callable[..., dict[str, float]] | None
compute_question_density: Callable[..., dict[str, float]] | None
compute_lexical_formality: Callable[..., float] | None
compute_sentiment_variance: Callable[..., float] | None
compute_intervention_count: Callable[..., int] | None
try:
    from ..agent_performance import (
        compute_intervention_count,
        compute_lexical_formality,
        compute_question_density,
        compute_sentiment_variance,
        compute_talk_ratios,
    )
except Exception:  # fallback if circular/import during very early load (should not happen)
    compute_talk_ratios = None
    compute_question_density = None
    compute_lexical_formality = None
    compute_sentiment_variance = None
    compute_intervention_count = None


AGENT_GREETING_PATTERNS = [
    "välkommen",
    "hej och välkommen",
    "tack för att du ringer",
    "mitt namn är",
    "du talar med",
    "teknisk support, hej",
    "jag kan hjälpa till med",
    "hur kan jag hjälpa",
]
CUSTOMER_OPENER_PATTERNS = [
    "jag ringer",
    "jag har ett problem",
    "jag behöver hjälp",
    "min faktura",
    "jag undrar",
]


def _score_speaker_role(segments: list[Any], speaker: str) -> tuple[int, int]:
    """Return (agent_score, customer_score) based on phrase heuristics."""
    agent_score = 0
    customer_score = 0
    for seg in segments:
        sp = getattr(seg, "speaker", None) or (
            seg.get("speaker") if isinstance(seg, dict) else None
        )
        if sp != speaker:
            continue
        text = (
            getattr(seg, "text", None) or (seg.get("text") if isinstance(seg, dict) else "") or ""
        ).lower()
        agent_score += sum(1 for p in AGENT_GREETING_PATTERNS if p in text)
        customer_score += sum(1 for p in CUSTOMER_OPENER_PATTERNS if p in text)
    return agent_score, customer_score


def infer_roles_with_support(
    segments: list[Any],
) -> tuple[dict[str, str], dict[str, float], dict[str, str]]:
    """Classify each speaker independently and return ``(roles, role_support, role_sources)``."""
    by_speaker: dict[str, list[Any]] = {}
    for seg in segments:
        speaker = seg.get("speaker") if isinstance(seg, dict) else seg.speaker
        if isinstance(speaker, str) and speaker.strip():
            by_speaker.setdefault(speaker, []).append(seg)
    roles: dict[str, str] = {}
    role_support: dict[str, float] = {}
    role_sources: dict[str, str] = {}
    no_evidence: set[str] = set()
    for speaker, turns in by_speaker.items():
        role = speaker_role(speaker)
        if role != "unknown":
            roles[speaker] = role
            role_support[speaker] = 1.0
            role_sources[speaker] = "explicit_label"
            continue
        if speaker.strip().casefold() == "unknown":
            roles[speaker] = "unknown"
            role_support[speaker] = 0.0
            role_sources[speaker] = "unknown"
            continue

        agent, customer = _score_speaker_role(turns, speaker)
        if agent != customer:
            role = "agent" if agent > customer else "customer"
            roles[speaker] = role
            role_support[speaker] = round(abs(agent - customer) / (agent + customer), 3)
            role_sources[speaker] = "lexical_heuristic"
        elif agent == 0:
            roles[speaker] = "unknown"
            role_support[speaker] = 0.0
            role_sources[speaker] = "no_evidence"
            no_evidence.add(speaker)
        else:
            roles[speaker] = "unknown"
            role_support[speaker] = 0.0
            role_sources[speaker] = "conflict_tie"

    # Only a two-party conversation supports inferring the other side by exclusion.
    if len(roles) == 2 and list(roles.values()).count("unknown") == 1:
        missing = next(sp for sp, role in roles.items() if role == "unknown")
        if missing in no_evidence:
            roles[missing] = "customer" if "agent" in roles.values() else "agent"
            role_support[missing] = 0.5
            role_sources[missing] = "exclusion"
    return roles, role_support, role_sources


def infer_roles(segments: list[Any]) -> dict[str, str]:
    """Classify each speaker independently, preserving explicit roles and ties."""
    roles, _, _ = infer_roles_with_support(segments)
    return roles


@register_analyzer("role")
class RoleAnalyzer(Analyzer):
    @property
    def name(self) -> str:
        return "role"

    @property
    def requires(self) -> list[str]:
        return ["sentiment"]  # sentiment_variance needs aligned sentiment results

    def analyze(self, ctx: AnalysisContext) -> dict[str, Any]:
        """Return role map + extended Fas 4.1 features.

        Structure:
            {
              "roles": {"SPEAKER_0": "agent", ...},  # backward compat primary
              "talk_ratios": {"agent": 0.62, "customer": 0.38},
              "question_density": {"agent": 0.8, ...},
              "lexical_formality": 0.72,
              "intervention_count": 1,
              "sentiment_variance": 0.12,  # only if sentiment in ctx.results
              ...
            }
        Callers that only need map do: role_map = d.get("roles", d) if isinstance...
        """
        segments = ctx.segments or []
        roles, role_support, role_sources = infer_roles_with_support(segments)

        # Annotate segment-level role provenance without altering ASR confidence.
        for seg in segments:
            if isinstance(seg, dict):
                sp = seg.get("speaker")
                if isinstance(sp, str) and sp in roles:
                    seg["role_confidence"] = role_support[sp]
                    seg["role_source"] = role_sources[sp]
            else:
                sp = getattr(seg, "speaker", None)
                if isinstance(sp, str) and sp in roles:
                    seg.role_confidence = role_support[sp]
                    seg.role_source = role_sources[sp]

        # --- Extended Fas 4.1 features (delegated to shared logic in agent_performance to avoid dupe) ---
        # Use the full compute_* when available (they handle dict/Segment, role_map etc.)
        if compute_talk_ratios is not None:
            ratios = compute_talk_ratios(segments, roles)
            a_talk = ratios.get("agent_talk_ratio", 0.5)
            c_talk = ratios.get("customer_talk_ratio", 0.5)
            talk_listen = ratios.get("talk_listen_ratio", 1.0)
        else:
            a_talk = c_talk = 0.5
            talk_listen = 1.0

        if compute_question_density is not None:
            qd = compute_question_density(segments, roles)
            qdens_a = qd.get("agent_question_density", 0.0)
            qdens_c = qd.get("customer_question_density", 0.0)
            a_turns = qd.get("num_agent_turns", 0)
            c_turns = qd.get("num_customer_turns", 0)
        else:
            qdens_a = qdens_c = 0.0
            a_turns = c_turns = 0

        form_score = (
            compute_lexical_formality(segments, roles)
            if compute_lexical_formality is not None
            else 0.5
        )

        inter = (
            compute_intervention_count(segments, roles)
            if compute_intervention_count is not None
            else 0
        )

        # sentiment_variance (needs prior sentiment results)
        var = 0.0
        sent = ctx.results.get("sentiment") if hasattr(ctx, "results") else None
        if compute_sentiment_variance is not None and sent and len(sent) == len(segments):
            var = compute_sentiment_variance(segments, roles, sent)

        out: dict[str, Any] = {
            "roles": roles,  # primary for role_map extraction
            "role_support": role_support,
            "role_sources": role_sources,
            "talk_ratios": {"agent": a_talk, "customer": c_talk, "talk_listen_ratio": talk_listen},
            "question_density": {"agent": qdens_a, "customer": qdens_c},
            "lexical_formality": form_score,
            "intervention_count": inter,
            "sentiment_variance": var,
            "num_agent_turns": a_turns,
            "num_customer_turns": c_turns,
        }
        return out
