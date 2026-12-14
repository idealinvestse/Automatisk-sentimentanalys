"""Agent Performance & Assessment Engine (Fas 4.1).

Core module for call center: computes quantitative per-call agent/customer metrics
(rule-based, zero LLM cost) + provides hooks for LLM-enriched coaching (4.1.2).

Design (per UTVECKLINGSPLAN_Fas4... v1.1):
- Modular, pure functions where possible.
- Produces Pydantic models (AgentMetrics, CustomerMetrics, CallAgentPerformance)
  that are dumped and merged into CallAnalysisReport.results["agent_performance"].
- Evidence-oriented: compliance_flags and local_coaching_hints are actionable.
- Hybrid-ready: local metrics feed into mistral_analyzer for detailed recs.
- Explicit integration point: call from pipeline.py (see _run_agent_performance).
- Pre-computation friendly: bounded content-hash cache on main entrypoint; aggregate functions for trends.
- Privacy: operates on original segments (PII redaction only affects LLM path).

Caching / invalidation strategy (v1.1):
- Per-call results use internal bounded OrderedDict cache keyed by _hash_for_cache(segments, role_map, sentiment_sig).
  Deterministic for identical input content. Invalidate naturally on new/different transcripts.
- For aggregates (agent trends/benchmark): caller (e.g. 4.3 insights_aggregator) should key by (agent_id, time_window).
  Recompute/invalidate on new calls for agent or TTL/scheduled.
- No external Redis yet (see Fas 4.5); this satisfies "smart caching from the beginning".

KPIs this enables (see plan):
- % of calls with specific coaching recs
- Empathy score correlation with CSAT (future)
- Reduction in manual QA sampling via auto-flags

Usage (direct from pipeline or CLI):
    from src.agent_performance import compute_call_agent_performance, CallAgentPerformance
    perf = compute_call_agent_performance(segments, role_map, sentiment_results=...)
    report.results["agent_performance"] = perf.model_dump()

    # Aggregation example
    team_perf = aggregate_team_performance([perf1, perf2, ...])
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from .core.call_identity import (
    evaluate_call_attribution,
    normalize_call_type,
    parse_aware_timestamp_utc,
    validate_agent_id,
)
from .core.closure_resolution import analyze_closure_and_resolution
from .core.models import Segment
from .core.word_turns import (
    build_verified_turn_view,
    intersect_intervals,
    intervals_duration,
    merge_intervals,
)
from .llm.schemas import (
    AgentMetrics,
    CallAgentPerformance,
    CustomerMetrics,
    MeasuredMetric,
    MetricEvidenceRef,
    MetricStatus,
)

logger = logging.getLogger(__name__)

SegmentInput = dict[str, Any] | Segment

# Simple bounded cache for per-call perf (keyed by content hash). Addresses plan requirement
# for pre-computation/smart caching "from the beginning". Invalidation is content-based (new
# transcript/role/sentiment -> new key). For cross-call agent aggregates use time/agent keys
# in caller (4.3/4.5). Size limited to avoid memory growth.
_PERF_CACHE: OrderedDict[str, CallAgentPerformance] = OrderedDict()
_MAX_PERF_CACHE_SIZE = 128

# -----------------------------------------------------------------------------
# Swedish callcenter lexical resources (conservative, extensible)
# -----------------------------------------------------------------------------

GREETING_KEYWORDS = {
    "hej",
    "hallå",
    "god dag",
    "välkommen",
    "hej hej",
    "tack för att du ringer",
    "hej och välkommen",
    "godmorgon",
    "god eftermiddag",
}

EMPATHY_MARKERS = {
    "jag förstår",
    "det förstår jag",
    "jag hör att",
    "det låter",
    "beklagar",
    "tyvärr",
    "jag är ledsen",
    "vi fixar det här",
    "jag ska hjälpa dig",
    "det är frustrerande",
    "jag kan tänka mig",
    "vi löser det tillsammans",
    "jag beklagar besväret",
    "tack för att du säger till",
}

DE_ESCALATION_MARKERS = {
    "vi ska kolla",
    "jag ordnar",
    "låt mig se",
    "jag tar det här",
    "vi återkommer",
    "jag återkopplar",
    "jag fixar",
    "det ska vi klara",
    "ingen fara",
    "vi kan erbjuda",
    "jag kan erbjuda",
}

COMPLIANCE_ISSUES = {
    "missing_greeting": "Agent hälsade inte kunden vid samtalets start",
    "no_empathy_on_frustration": "Kunden visade frustration men agent visade ingen empati",
    "dominating_airtime": "Agent talade betydligt mer än kunden (risk för att inte lyssna)",
}

RESOLUTION_MARKERS = {
    "tack",
    "det var bra",
    "perfekt",
    "jättebra",
    "det löste sig",
    "tack så mycket",
    "det var hjälpsamt",
    "bra",
    "ok då",
    "då är det klart",
}

FORMAL_MARKERS = {
    "jag förstår",
    "enligt",
    "avtal",
    "enligt våra villkor",
    "jag kontrollerar",
    "jag undersöker",
    "vi kommer att",
    "jag återkommer inom",
    "bekräftar",
    "jag noterar",
    "för att säkerställa",
}

CASUAL_MARKERS = {
    "okej",
    "japp",
    "fixar",
    "kollar snabbt",
    "typ",
    "ungefär",
    "kanske",
    "vet inte",
    "kan inte säga",
    "lugnt",
    "no problem",
}


_METRIC_METHOD_VERSION = "metrics_v2"
_AGENT_AGG_METHOD_VERSION = "agent_agg_v3"

_CONFIRMING_BACKCHANNEL_RE = re.compile(
    r"^\s*(?:mm+|mhm|aha|jaha|ja|okej|ok|precis|just\s+det|absolut|förstår|jag\s+förstår|jag\s+hör)[.!,\s]*$",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:inte|ej|aldrig)\b", re.IGNORECASE)
_CUT_IN_CUE_RE = re.compile(
    r"\b(?:vänta|men|nej\s+vänta|alltså|ursäkta\s+men|hördudu|stopp)\b", re.IGNORECASE
)
_INTERRUPTION_PROTEST_RE = re.compile(
    r"\b(?:låt\s+mig|avbryt\w*|tala\s+klart|prata\s+klart|som\s+jag\s+sa|fick\s+inte\s+tala)\b",
    re.IGNORECASE,
)
_WH_QUESTION_START_RE = re.compile(
    r"^(?:(?:okej|men|så|då|och|ja|hej|ursäkta|förlåt)[,\s]+)*"
    r"(?:vad|hur|varför|när|var|vem|vilken|vilket|vilka|huruvida)\b",
    re.IGNORECASE,
)
_YES_NO_INVERSION_START_RE = re.compile(
    r"^(?:(?:okej|men|så|då|och|ja|hej|ursäkta|förlåt)[,\s]+)*"
    r"(?:kan|skulle|vill|har|får|är|finns|behöver|vet|ska|blir|gör|hinner|stämmer)\s+"
    r"(?:du|ni|jag|vi|man|det|ni)\b",
    re.IGNORECASE,
)
_CONJUNCTION_QUESTION_SPLIT_RE = re.compile(
    r"\s+\b(?:och|samt|eller)\b\s+(?="
    r"(?:vad|hur|varför|när|var|vem|vilken|vilket|vilka|huruvida)\b|"
    r"(?:kan|skulle|vill|har|får|är|finns|behöver|vet|ska|blir|gör|hinner|stämmer)\s+"
    r"(?:du|ni|jag|vi|man|det|ni)\b"
    r")",
    re.IGNORECASE,
)
_FRUSTRATION_RE = re.compile(
    r"\b(?:arg|frustrer\w*|inte\s+bra|fel|funkar\s+inte|fungerar\s+inte|vänta|skandal|missnöjd)\b",
    re.IGNORECASE,
)


def _turn_evidence_ref(turn: dict[str, Any]) -> MetricEvidenceRef:
    raw_role = str(turn.get("effective_role") or turn.get("role") or "unknown")
    role: Literal["agent", "customer", "unknown"] = (
        raw_role if raw_role in {"agent", "customer"} else "unknown"  # type: ignore[assignment]
    )
    raw_tsrc = str(turn.get("timing_source") or "missing")
    t_src: Literal["word_timestamps", "segment_fallback", "missing"] = (
        raw_tsrc if raw_tsrc in {"word_timestamps", "segment_fallback", "missing"} else "missing"  # type: ignore[assignment]
    )
    return MetricEvidenceRef(
        turn_id=str(turn.get("turn_id") or "t0"),
        role=role,
        segment_indices=[int(i) for i in (turn.get("segment_indices") or [])],
        word_refs=[dict(r) for r in (turn.get("word_refs") or [])],
        start=turn.get("start"),
        end=turn.get("end"),
        timing_source=t_src,
        speaker_source=turn.get("speaker_source"),
        overlap=bool(turn.get("overlap")),
    )


def _segment_duration(seg: dict[str, Any] | Segment) -> float:
    """Return duration in seconds for a segment (0.0 when timing missing/invalid)."""
    if isinstance(seg, dict):
        if "start" not in seg or "end" not in seg:
            return 0.0
        props = seg.get("properties")
        if isinstance(props, dict) and props.get("timing_known") is False:
            return 0.0
        try:
            return max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        except (TypeError, ValueError):
            return 0.0
    props = getattr(seg, "properties", None)
    if isinstance(props, dict) and props.get("timing_known") is False:
        return 0.0
    try:
        return max(0.0, float(getattr(seg, "end", 0.0)) - float(getattr(seg, "start", 0.0)))
    except (TypeError, ValueError):
        return 0.0


def _get_text(seg: dict[str, Any] | Segment) -> str:
    if isinstance(seg, dict):
        return str(seg.get("text", "") or "").strip()
    return str(getattr(seg, "text", "") or "").strip()


def _seg_cache_entry(seg: dict[str, Any] | Segment) -> dict[str, Any]:
    if isinstance(seg, dict):
        props = seg.get("properties")
        timing_known = props.get("timing_known") if isinstance(props, dict) else None
        call_ending = (
            props.get("call_ending") or props.get("ending") or props.get("ending_type")
            if isinstance(props, dict)
            else None
        )
        words = [
            (w.get("word"), w.get("speaker"), w.get("start"), w.get("end"), w.get("overlap"))
            for w in (seg.get("words") or [])
            if isinstance(w, dict)
        ]
        return {
            "speaker": str(seg.get("speaker") or seg.get("speaker_label") or "UNKNOWN"),
            "text": _get_text(seg),
            "start": seg.get("start") if "start" in seg else None,
            "end": seg.get("end") if "end" in seg else None,
            "timing_known": timing_known,
            "call_ending": call_ending,
            "words": words,
        }
    props = getattr(seg, "properties", None)
    timing_known = props.get("timing_known") if isinstance(props, dict) else None
    call_ending = (
        props.get("call_ending") or props.get("ending") or props.get("ending_type")
        if isinstance(props, dict)
        else None
    )
    words = [
        (w.word, w.speaker, w.start, w.end, w.overlap) for w in (getattr(seg, "words", None) or [])
    ]
    return {
        "speaker": str(getattr(seg, "speaker", None) or "UNKNOWN"),
        "text": _get_text(seg),
        "start": getattr(seg, "start", None),
        "end": getattr(seg, "end", None),
        "timing_known": timing_known,
        "call_ending": call_ending,
        "words": words,
    }


def _hash_for_cache(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None,
    sentiment_sig: str | None,
) -> str:
    """Hash every metric input, including word speakers, timing availability, and sentiment."""
    turns = [_seg_cache_entry(s) for s in (segments or [])]
    raw = json.dumps(
        (turns, role_map or {}, sentiment_sig, _METRIC_METHOD_VERSION),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def count_questions_in_text(text: str) -> int:
    """Count distinct question acts, merging '?' and wh-words in the same clause."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0

    total = 0
    # Keep terminal punctuation markers on sentence/clause chunks.
    chunks = re.findall(r"[^.!?\n]+(?:[!?]+|\.)?", cleaned)
    for raw_chunk in chunks:
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        if chunk.endswith("?"):
            total += 1
            continue
        if chunk.endswith(".") or chunk.endswith("!"):
            continue
        # Unpunctuated ASR clause: split coordinated interrogative sub-clauses only.
        for sub in _CONJUNCTION_QUESTION_SPLIT_RE.split(chunk):
            sub_clean = sub.strip()
            if not sub_clean:
                continue
            if _WH_QUESTION_START_RE.match(sub_clean) or _YES_NO_INVERSION_START_RE.match(
                sub_clean
            ):
                total += 1
    return total


# -----------------------------------------------------------------------------
# Core metric computers (rule-based, fast, Swedish callcenter tuned)
# -----------------------------------------------------------------------------


def compute_talk_ratios(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute interval-union talk ratios without double-counting or fabricated defaults."""
    turn_view = view or build_verified_turn_view(segments or [], role_map=role_map)
    turns = list(turn_view.get("turns") or [])

    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    agent_intervals: list[tuple[float, float]] = []
    cust_intervals: list[tuple[float, float]] = []
    unknown_intervals: list[tuple[float, float]] = []
    timed_turn_count = 0

    for t in turns:
        t_start = t.get("start")
        t_end = t.get("end")
        if (
            t.get("timing_source") == "missing"
            or t_start is None
            or t_end is None
            or float(t_end) <= float(t_start)
        ):
            continue
        timed_turn_count += 1
        interval = (float(t_start), float(t_end))
        eff = t.get("effective_role")
        if eff == "agent":
            agent_intervals.append(interval)
        elif eff == "customer":
            cust_intervals.append(interval)
        else:
            unknown_intervals.append(interval)

    if timed_turn_count == 0:
        timing_status: Literal["measured", "partial", "missing"] = "missing"
    elif timed_turn_count == len(turns):
        timing_status = "measured"
    else:
        timing_status = "partial"

    agent_time = intervals_duration(agent_intervals)
    cust_time = intervals_duration(cust_intervals)
    all_time = intervals_duration(agent_intervals + cust_intervals + unknown_intervals)
    identified_union = intervals_duration(agent_intervals + cust_intervals)
    unknown_only_time = max(0.0, all_time - identified_union)

    unknown_ratio = round(unknown_only_time / all_time, 3) if all_time > 0 else None
    total_talk_time_s = round(all_time, 3) if timing_status != "missing" else None

    if not agent_turns or timing_status == "missing":
        agent_ratio: float | None = None
    elif (agent_time + cust_time) > 0:
        agent_ratio = round(agent_time / (agent_time + cust_time), 3)
    else:
        agent_ratio = None

    if not cust_turns or timing_status == "missing":
        cust_ratio: float | None = None
    elif (agent_time + cust_time) > 0:
        cust_ratio = round(cust_time / (agent_time + cust_time), 3)
    else:
        cust_ratio = None

    if agent_turns and cust_turns and cust_time > 0 and timing_status != "missing":
        talk_listen: float | None = round(agent_time / cust_time, 2)
    else:
        talk_listen = None

    return {
        "agent_talk_ratio": agent_ratio,
        "customer_talk_ratio": cust_ratio,
        "talk_listen_ratio": talk_listen,
        "agent_talk_time_s": round(agent_time, 3) if timing_status != "missing" else None,
        "customer_talk_time_s": round(cust_time, 3) if timing_status != "missing" else None,
        "total_talk_time_s": total_talk_time_s,
        "unknown_role_time_ratio": unknown_ratio,
        "timing_status": timing_status,
        "num_agent_turns": len(agent_turns),
        "num_customer_turns": len(cust_turns),
    }


def compute_question_density(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Count delimited question acts per verified agent and customer turn."""
    turn_view = view or build_verified_turn_view(segments or [], role_map=role_map)
    turns = list(turn_view.get("turns") or [])

    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    agent_qs: int | None = (
        sum(count_questions_in_text(str(t.get("text") or "")) for t in agent_turns)
        if agent_turns
        else None
    )
    cust_qs: int | None = (
        sum(count_questions_in_text(str(t.get("text") or "")) for t in cust_turns)
        if cust_turns
        else None
    )
    return {
        "agent_question_count": agent_qs,
        "customer_question_count": cust_qs,
        "agent_question_density": (
            round(agent_qs / len(agent_turns), 2) if agent_qs is not None else None
        ),
        "customer_question_density": (
            round(cust_qs / len(cust_turns), 2) if cust_qs is not None else None
        ),
        "num_agent_turns": len(agent_turns),
        "num_customer_turns": len(cust_turns),
    }


def compute_lexical_formality(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> float | None:
    """0.0..1.0 formality over verified agent turns, or None if no agent identified."""
    turn_view = view or build_verified_turn_view(segments or [], role_map=role_map)
    agent_texts = [
        str(t.get("text") or "").lower()
        for t in (turn_view.get("turns") or [])
        if t.get("effective_role") == "agent" and str(t.get("text") or "").strip()
    ]
    if not agent_texts:
        return None
    formal_hits = sum(1 for t in agent_texts for m in FORMAL_MARKERS if m in t)
    casual_hits = sum(1 for t in agent_texts for m in CASUAL_MARKERS if m in t)
    score = 0.55 + 0.15 * (formal_hits - casual_hits)
    return max(0.0, min(1.0, round(score, 2)))


def compute_sentiment_variance(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> float | None:
    """Variance of valid sentiment for verified agent turns, or None when < 2 observations."""
    turn_view = view or build_verified_turn_view(
        segments or [], role_map=role_map, sentiment_results=sentiment_results
    )
    if not turn_view.get("sentiment_provided"):
        return None
    agent_scores = [
        float(t["sentiment"])
        for t in (turn_view.get("turns") or [])
        if t.get("effective_role") == "agent"
        and t.get("sentiment_status") == "measured"
        and t.get("sentiment") is not None
    ]
    if len(agent_scores) < 2:
        return None
    mean = sum(agent_scores) / len(agent_scores)
    var = sum((x - mean) ** 2 for x in agent_scores) / len(agent_scores)
    return round(max(0.0, min(1.0, var)), 3)


def compute_turn_timing_dynamics(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate positive pauses, confirming overlaps, overlap review, and disruptive cut-ins."""
    turn_view = view or build_verified_turn_view(segments or [], role_map=role_map)
    turns = list(turn_view.get("turns") or [])

    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    if not agent_turns:
        return {
            "timing_status": "missing",
            "overlap_s": None,
            "positive_pause_count": None,
            "confirming_overlap_count": None,
            "review_overlap": False,
            "interventions": None,
            "events": [],
        }

    timed_turns = [
        t
        for t in turns
        if t.get("timing_source") != "missing"
        and t.get("start") is not None
        and t.get("end") is not None
        and float(t["end"]) > float(t["start"])
    ]
    if not timed_turns:
        return {
            "timing_status": "missing",
            "overlap_s": None,
            "positive_pause_count": None,
            "confirming_overlap_count": None,
            "review_overlap": False,
            "interventions": None,
            "events": [],
        }

    timing_status = "measured" if len(timed_turns) == len(turns) else "partial"
    agent_intervals = [
        (float(t["start"]), float(t["end"]))
        for t in timed_turns
        if t.get("effective_role") == "agent"
    ]
    cust_intervals = [
        (float(t["start"]), float(t["end"]))
        for t in timed_turns
        if t.get("effective_role") == "customer"
    ]
    simul_intervals = [
        (float(t["start"]), float(t["end"]))
        for t in timed_turns
        if t.get("overlap") and len(set(t.get("overlap_speakers") or [])) > 1
    ]
    overlap_intervals = merge_intervals(
        intersect_intervals(agent_intervals, cust_intervals) + simul_intervals
    )
    overlap_s = round(intervals_duration(overlap_intervals), 3)

    events: list[dict[str, Any]] = []
    positive_pauses = 0
    confirming_overlaps = 0
    review_overlap = bool(overlap_s >= 0.5)
    interventions = 0

    chronological = sorted(timed_turns, key=lambda item: (float(item["start"]), float(item["end"])))
    identified_chrono = [
        t for t in chronological if t.get("effective_role") in {"agent", "customer"}
    ]
    for prev_t, curr_t in zip(identified_chrono, identified_chrono[1:], strict=False):
        if prev_t.get("effective_role") != curr_t.get("effective_role"):
            gap = float(curr_t["start"]) - float(prev_t["end"])
            if gap > 0.3:
                positive_pauses += 1
                events.append(
                    {
                        "type": "positive_pause",
                        "turn_id": curr_t.get("turn_id"),
                        "speaker": curr_t.get("speaker"),
                        "role": curr_t.get("effective_role"),
                        "time": float(curr_t["start"]),
                        "gap_s": round(gap, 3),
                    }
                )

    cust_timed = [t for t in chronological if t.get("effective_role") == "customer"]
    agent_timed = [t for t in chronological if t.get("effective_role") == "agent"]

    confirming_only_mask = bool(agent_timed and cust_timed and overlap_s > 0)
    for a_idx, a_t in enumerate(agent_timed):
        a_start, a_end = float(a_t["start"]), float(a_t["end"])
        a_text = str(a_t.get("text") or "").strip()
        is_confirming = (
            (a_end - a_start) < 1.5
            and len(a_text.split()) <= 2
            and "?" not in a_text
            and not _NEGATION_RE.search(a_text)
            and bool(_CONFIRMING_BACKCHANNEL_RE.match(a_text))
        )
        for c_t in cust_timed:
            c_start, c_end = float(c_t["start"]), float(c_t["end"])
            ov_dur = min(a_end, c_end) - max(a_start, c_start)
            if ov_dur <= 1e-6:
                continue
            if is_confirming:
                confirming_overlaps += 1
                events.append(
                    {
                        "type": "confirming_overlap",
                        "turn_id": a_t.get("turn_id"),
                        "speaker": a_t.get("speaker"),
                        "role": "agent",
                        "time": round(max(a_start, c_start), 3),
                        "overlap_s": round(ov_dur, 3),
                    }
                )
                continue

            confirming_only_mask = False
            agent_cut_in = a_start > c_start + 0.05 and a_start < c_end - 0.05
            protest = bool(_INTERRUPTION_PROTEST_RE.search(str(c_t.get("text") or "")))
            if not protest:
                later_cust = [
                    ct for ct in cust_timed if float(ct["start"]) >= a_start and ct is not c_t
                ]
                if later_cust:
                    protest = bool(
                        _INTERRUPTION_PROTEST_RE.search(str(later_cust[0].get("text") or ""))
                    )
            cut_cue = bool(_CUT_IN_CUE_RE.search(a_text))

            if ov_dur >= 0.5 and agent_cut_in and (cut_cue or protest):
                interventions += 1
                review_overlap = True
                events.append(
                    {
                        "type": "potential_disruptive_interruption",
                        "turn_id": a_t.get("turn_id"),
                        "speaker": a_t.get("speaker"),
                        "role": "agent",
                        "time": round(a_start, 3),
                        "overlap_s": round(ov_dur, 3),
                        "index": a_idx,
                    }
                )
            elif ov_dur >= 0.5:
                review_overlap = True
                events.append(
                    {
                        "type": "overlap_review",
                        "turn_id": a_t.get("turn_id"),
                        "speaker": a_t.get("speaker"),
                        "role": "agent",
                        "time": round(max(a_start, c_start), 3),
                        "overlap_s": round(ov_dur, 3),
                    }
                )

    if (
        confirming_only_mask
        and interventions == 0
        and not any(e["type"] == "overlap_review" for e in events)
    ):
        review_overlap = False

    return {
        "timing_status": timing_status,
        "overlap_s": overlap_s,
        "positive_pause_count": positive_pauses,
        "confirming_overlap_count": confirming_overlaps,
        "review_overlap": review_overlap,
        "interventions": interventions,
        "events": events,
    }


def compute_intervention_count(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> int | None:
    """Return potential disruptive agent interruption count (or None without timing/agent)."""
    dyn = compute_turn_timing_dynamics(segments, role_map=role_map, view=view)
    raw = dyn.get("interventions")
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) else None


def compute_empathy_and_deescalation(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute local empathy and de-escalation without fabricated fallback values."""
    turn_view = view or build_verified_turn_view(
        segments or [], role_map=role_map, sentiment_results=sentiment_results
    )
    turns = list(turn_view.get("turns") or [])
    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    if not agent_turns:
        return {
            "empathy_score": None,
            "empathy_status": "not_evaluable",
            "empathy_reason": "no_identified_agent",
            "empathy_opportunities": None,
            "empathy_evidence_refs": [],
            "de_escalation_effectiveness": None,
            "de_escalation_status": "not_evaluable",
            "de_escalation_reason": "no_identified_agent",
            "de_escalation_observations": 0,
        }

    if not cust_turns:
        return {
            "empathy_score": None,
            "empathy_status": "not_evaluable",
            "empathy_reason": "no_customer_turns",
            "empathy_opportunities": None,
            "empathy_evidence_refs": [],
            "de_escalation_effectiveness": None,
            "de_escalation_status": "not_evaluable",
            "de_escalation_reason": "no_customer_turns",
            "de_escalation_observations": 0,
        }

    empathy_hits = 0
    opportunities = 0
    empathy_refs: list[MetricEvidenceRef] = []
    recovery_scores: list[float] = []
    cust_measured_count = 0
    cust_excluded_or_missing = False

    prev_cust_neg_idx: int | None = None
    for i, turn in enumerate(turns):
        eff = turn.get("effective_role")
        text = str(turn.get("text") or "").lower()
        if eff == "customer":
            if turn.get("sentiment_status") == "measured" and turn.get("sentiment") is not None:
                cust_measured_count += 1
                if float(turn["sentiment"]) < -0.3:
                    prev_cust_neg_idx = i
                    opportunities += 1
                else:
                    prev_cust_neg_idx = None
            else:
                cust_excluded_or_missing = True
                prev_cust_neg_idx = None
            continue

        if eff == "agent" and prev_cust_neg_idx is not None:
            has_empathy = any(m in text for m in EMPATHY_MARKERS)
            has_deesc = any(m in text for m in DE_ESCALATION_MARKERS)
            if has_empathy or has_deesc:
                empathy_hits += 1
                empathy_refs.append(_turn_evidence_ref(turn))
            for j in range(i + 1, min(i + 3, len(turns))):
                next_t = turns[j]
                if next_t.get("effective_role") == "customer":
                    if (
                        next_t.get("sentiment_status") != "measured"
                        or next_t.get("sentiment") is None
                    ):
                        break
                    next_sc = float(next_t["sentiment"])
                    if next_sc > -0.2:
                        recovery_scores.append(1.0)
                    elif next_sc < -0.4:
                        recovery_scores.append(0.0)
                    else:
                        recovery_scores.append(0.5)
                    break
            prev_cust_neg_idx = None

    sentiment_provided = bool(turn_view.get("sentiment_provided"))
    sentiment_failed = bool(turn_view.get("sentiment_failed"))

    if opportunities > 0:
        emp_score: float | None = round(min(1.0, empathy_hits / opportunities), 2)
        emp_status: MetricStatus = "measured"
        emp_reason: str | None = None
        emp_opps_out: int | None = opportunities
    elif (
        not sentiment_provided
        or sentiment_failed
        or cust_measured_count == 0
        or cust_excluded_or_missing
    ):
        emp_score = None
        emp_status = "not_evaluable"
        if not sentiment_provided:
            emp_reason = "sentiment_not_provided"
        elif sentiment_failed:
            emp_reason = "sentiment_unavailable"
        else:
            emp_reason = "mixed_or_missing_customer_sentiment"
        emp_opps_out = None
    else:
        emp_score = None
        emp_status = "not_applicable"
        emp_reason = "no_customer_frustration"
        emp_opps_out = 0

    if recovery_scores:
        deesc_score: float | None = round(sum(recovery_scores) / len(recovery_scores), 2)
        deesc_status: MetricStatus = "measured"
        deesc_reason: str | None = None
    elif opportunities > 0:
        deesc_score = None
        deesc_status = "not_evaluable"
        deesc_reason = "missing_followup_sentiment"
    elif emp_status == "not_applicable":
        deesc_score = None
        deesc_status = "not_applicable"
        deesc_reason = "no_customer_frustration"
    else:
        deesc_score = None
        deesc_status = "not_evaluable"
        deesc_reason = emp_reason

    return {
        "empathy_score": emp_score,
        "empathy_status": emp_status,
        "empathy_reason": emp_reason,
        "empathy_opportunities": emp_opps_out,
        "empathy_evidence_refs": empathy_refs,
        "de_escalation_effectiveness": deesc_score,
        "de_escalation_status": deesc_status,
        "de_escalation_reason": deesc_reason,
        "de_escalation_observations": len(recovery_scores),
    }


def compute_compliance_flags(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    talk_ratios: dict[str, Any] | None = None,
    *,
    view: dict[str, Any] | None = None,
) -> list[str]:
    """Rule-based compliance flags restricted strictly to verified turns."""
    if not segments:
        return []
    turn_view = view or build_verified_turn_view(segments, role_map=role_map)
    turns = list(turn_view.get("turns") or [])
    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    if not agent_turns:
        return []

    flags: list[str] = []

    first_agent_text = str(agent_turns[0].get("text") or "").lower()
    if first_agent_text and not any(g in first_agent_text for g in GREETING_KEYWORDS):
        flags.append("missing_greeting")

    has_any_empathy = any(
        any(m in str(t.get("text") or "").lower() for m in EMPATHY_MARKERS) for t in agent_turns
    )
    has_frustration = any(_FRUSTRATION_RE.search(str(t.get("text") or "")) for t in cust_turns)
    if has_frustration and not has_any_empathy:
        flags.append("no_empathy_on_frustration")

    tl_ratio = talk_ratios.get("talk_listen_ratio") if talk_ratios else None
    if isinstance(tl_ratio, int | float) and tl_ratio > 2.5:
        flags.append("dominating_airtime")

    return flags


# -----------------------------------------------------------------------------
# Public API - main entry for per-call performance
# -----------------------------------------------------------------------------


def _build_metric_entry(
    *,
    value: float | int | None,
    unit: str,
    opportunities: int | None = None,
    observations: int = 0,
    status: MetricStatus | None = None,
    reason: str | None = None,
    evidence_refs: list[MetricEvidenceRef] | None = None,
) -> MeasuredMetric:
    resolved_status: MetricStatus = (
        status if status is not None else ("measured" if value is not None else "not_evaluable")
    )
    return MeasuredMetric(
        value=value if resolved_status == "measured" else None,
        unit=unit,
        status=resolved_status,
        reason=reason,
        opportunities=opportunities,
        observations=observations,
        evidence_refs=list(evidence_refs or []),
        method_version=_METRIC_METHOD_VERSION,
    )


def compute_call_agent_performance(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    profile_name: str = "callcenter",
) -> CallAgentPerformance:
    """Compute per-call agent/customer metrics using verified word turns without fake fallbacks."""
    if not segments:
        zero_agent = AgentMetrics(
            status="not_evaluable",
            status_reason="empty_transcript",
            timing_status="missing",
        )
        zero_cust = CustomerMetrics()
        return CallAgentPerformance(
            agent=zero_agent,
            customer=zero_cust,
            evidence_summary=None,
        )

    cache_key = _hash_for_cache(
        segments,
        role_map,
        (
            json.dumps(sentiment_results, default=str, ensure_ascii=False)
            if sentiment_results
            else None
        ),
    )
    if cache_key in _PERF_CACHE:
        _PERF_CACHE.move_to_end(cache_key)
        logger.debug("agent_performance cache hit for %s", cache_key)
        return _PERF_CACHE[cache_key]

    turn_view = build_verified_turn_view(
        segments, role_map=role_map, sentiment_results=sentiment_results
    )
    turns = list(turn_view.get("turns") or [])
    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    ratios = compute_talk_ratios(segments, role_map, view=turn_view)
    qdens = compute_question_density(segments, role_map, view=turn_view)
    formality = compute_lexical_formality(segments, role_map, view=turn_view)
    variance = compute_sentiment_variance(segments, role_map, sentiment_results, view=turn_view)
    timing_dyn = compute_turn_timing_dynamics(segments, role_map, view=turn_view)
    emp_deesc = compute_empathy_and_deescalation(
        segments, role_map, sentiment_results, view=turn_view
    )
    flags = compute_compliance_flags(segments, role_map, ratios, view=turn_view)

    has_agent = len(agent_turns) > 0
    agent_status: MetricStatus = "measured" if has_agent else "not_evaluable"
    agent_reason = None if has_agent else "no_identified_agent"
    agent_refs = [_turn_evidence_ref(t) for t in agent_turns[:5]]

    timing_status = ratios["timing_status"]
    timing_missing_reason = (
        agent_reason
        if not has_agent
        else ("missing_timing" if timing_status == "missing" else None)
    )
    metrics_v2: dict[str, MeasuredMetric] = {
        "talk_ratio": _build_metric_entry(
            value=ratios["agent_talk_ratio"],
            unit="ratio",
            observations=len(agent_turns),
            reason=timing_missing_reason
            or ("missing_customer_time" if ratios["agent_talk_ratio"] is None else None),
            evidence_refs=agent_refs,
        ),
        "talk_listen_ratio": _build_metric_entry(
            value=ratios["talk_listen_ratio"],
            unit="ratio",
            observations=len(agent_turns) if ratios["talk_listen_ratio"] is not None else 0,
            reason=timing_missing_reason
            or ("missing_customer_time" if ratios["talk_listen_ratio"] is None else None),
        ),
        "question_count": _build_metric_entry(
            value=qdens["agent_question_count"],
            unit="count",
            observations=len(agent_turns),
            reason=agent_reason,
            evidence_refs=agent_refs,
        ),
        "question_density": _build_metric_entry(
            value=qdens["agent_question_density"],
            unit="questions_per_turn",
            observations=len(agent_turns),
            reason=agent_reason,
        ),
        "lexical_formality": _build_metric_entry(
            value=formality,
            unit="score_0_1",
            observations=len(agent_turns),
            reason=agent_reason,
        ),
        "sentiment_variance": _build_metric_entry(
            value=variance,
            unit="variance",
            observations=len(agent_turns) if variance is not None else 0,
            reason=agent_reason or ("insufficient_agent_sentiment" if variance is None else None),
        ),
        "empathy": _build_metric_entry(
            value=emp_deesc["empathy_score"],
            unit="score_0_1",
            status=emp_deesc["empathy_status"],
            reason=emp_deesc["empathy_reason"],
            opportunities=emp_deesc["empathy_opportunities"],
            observations=len(emp_deesc["empathy_evidence_refs"]),
            evidence_refs=emp_deesc["empathy_evidence_refs"],
        ),
        "de_escalation": _build_metric_entry(
            value=emp_deesc["de_escalation_effectiveness"],
            unit="score_0_1",
            status=emp_deesc["de_escalation_status"],
            reason=emp_deesc["de_escalation_reason"],
            opportunities=emp_deesc["empathy_opportunities"],
            observations=emp_deesc["de_escalation_observations"],
        ),
        "overlap_seconds": _build_metric_entry(
            value=timing_dyn["overlap_s"],
            unit="seconds",
            observations=len(timing_dyn["events"]),
            reason=timing_missing_reason,
        ),
        "interventions": _build_metric_entry(
            value=timing_dyn["interventions"],
            unit="count",
            observations=len(agent_turns) if timing_dyn["interventions"] is not None else 0,
            reason=timing_missing_reason,
        ),
        "unknown_role_time_ratio": _build_metric_entry(
            value=ratios["unknown_role_time_ratio"],
            unit="ratio",
            observations=len(turns) if ratios["unknown_role_time_ratio"] is not None else 0,
            reason="missing_timing" if ratios["unknown_role_time_ratio"] is None else None,
        ),
    }

    agent_m = AgentMetrics(
        talk_ratio=ratios["agent_talk_ratio"],
        talk_listen_ratio=ratios["talk_listen_ratio"],
        question_density=qdens["agent_question_density"],
        question_count=qdens["agent_question_count"],
        lexical_formality=formality,
        sentiment_variance=variance,
        intervention_count=timing_dyn["interventions"],
        empathy_score=emp_deesc["empathy_score"],
        de_escalation_effectiveness=emp_deesc["de_escalation_effectiveness"],
        compliance_flags=flags,
        num_agent_turns=int(qdens["num_agent_turns"]),
        num_customer_turns=int(qdens["num_customer_turns"]),
        total_talk_time_s=ratios["total_talk_time_s"],
        status=agent_status,
        status_reason=agent_reason,
        overlap_seconds=timing_dyn["overlap_s"],
        positive_pause_count=timing_dyn["positive_pause_count"],
        overlap_review_needed=bool(timing_dyn["review_overlap"]),
        unknown_role_time_ratio=ratios["unknown_role_time_ratio"],
        timing_status=timing_status,
        metrics_v2=metrics_v2,
        method_version=_METRIC_METHOD_VERSION,
    )

    cr_eval = analyze_closure_and_resolution(
        segments,
        role_map=role_map,
        sentiment_results=sentiment_results,
        view=turn_view,
    )
    cust_scores: list[float] = []
    frust = 0
    for t in cust_turns:
        if t.get("sentiment_status") == "measured" and t.get("sentiment") is not None:
            sc = float(t["sentiment"])
            cust_scores.append(sc)
            if sc < -0.6:
                frust += 1

    slope: float | None = (
        round(cust_scores[-1] - cust_scores[0], 2) if len(cust_scores) >= 2 else None
    )
    res_ind = cr_eval["customer_resolution_indicators"]
    res_metric = _build_metric_entry(
        value=res_ind,
        unit="score_0_1",
        status="measured" if res_ind is not None else "not_evaluable",
        reason=None if res_ind is not None else "insufficient_resolution_evidence",
        observations=len(cust_turns),
    )

    cust_m = CustomerMetrics(
        talk_ratio=ratios["customer_talk_ratio"],
        sentiment_slope=slope,
        sentiment_observations=len(cust_scores),
        frustration_peaks=frust,
        question_count=qdens["customer_question_count"],
        resolution_indicators=res_ind,
        resolution_status=cr_eval["resolution_status"],
        resolution_confirmed=bool(cr_eval["resolution_confirmed"]),
        closure_status=cr_eval["closure_status"],
        ending_type=cr_eval["ending_type"],
        pending_owner=cr_eval["resolution_owner"],
        pending_timeframe=cr_eval["resolution_timeframe"],
        customer_recovery=cr_eval["customer_recovery"],
        metrics_v2={"resolution": res_metric},
    )

    hints: list[str] = []
    if has_agent:
        if "missing_greeting" in flags:
            hints.append(
                "Agent bör inleda med en tydlig hälsningsfras (t.ex. 'Hej, välkommen till kundtjänst')."
            )
        if "no_empathy_on_frustration" in flags:
            hints.append(
                "Vid tecken på frustration: använd empatifraser som 'Jag förstår att det här är frustrerande' tidigt."
            )
        if agent_m.talk_listen_ratio is not None and agent_m.talk_listen_ratio > 2.0:
            hints.append(
                "Agent dominerar taltiden – ställ fler öppna frågor och låt kunden tala färdigt."
            )
        if (
            agent_m.empathy_score is not None
            and (emp_deesc.get("empathy_opportunities") or 0) > 0
            and agent_m.empathy_score < 0.3
        ):
            hints.append("Fler empatimarkörer behövs efter kundens negativa yttranden.")

    evidence_sum = None
    if flags or hints:
        evidence_sum = "Lokala signaler: " + "; ".join(flags + hints[:2])

    perf = CallAgentPerformance(
        agent=agent_m,
        customer=cust_m,
        local_coaching_hints=hints,
        evidence_summary=evidence_sum,
    )
    emp_log = f"{agent_m.empathy_score:.2f}" if agent_m.empathy_score is not None else "n/a"
    logger.debug(
        "Agent performance computed | status=%s agent_turns=%d empathy=%s flags=%s",
        agent_m.status,
        agent_m.num_agent_turns,
        emp_log,
        flags,
    )

    _PERF_CACHE[cache_key] = perf
    if len(_PERF_CACHE) > _MAX_PERF_CACHE_SIZE:
        _PERF_CACHE.popitem(last=False)
    return perf


# -----------------------------------------------------------------------------
# Aggregation for agent-level views (trends, benchmarking) - used by 4.3 later
# -----------------------------------------------------------------------------


def _mean_or_none(values: list[float | None]) -> tuple[float | None, int]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None, 0
    return round(sum(present) / len(present), 3), len(present)


def _safe_parse_utc(raw: Any) -> datetime | None:
    if raw is None:
        return None
    try:
        return parse_aware_timestamp_utc(raw)
    except ValueError:
        return None


def _compute_empathy_trend(
    ordered_calls: Sequence[tuple[datetime | None, str, CallAgentPerformance]],
) -> tuple[str, str | None]:
    if not ordered_calls:
        return "insufficient_data", "insufficient_observations"
    if any(occ is None for occ, _, _ in ordered_calls):
        return "not_evaluable", "missing_occurred_at"
    emp_points = [
        (occ, cid, float(perf.agent.empathy_score))
        for occ, cid, perf in ordered_calls
        if perf.agent.empathy_score is not None and occ is not None
    ]
    if len(emp_points) < 4:
        return "insufficient_data", "insufficient_observations"
    emp_points.sort(key=lambda item: (item[0], item[1]))
    mid = len(emp_points) // 2
    e1 = sum(v for _, _, v in emp_points[:mid]) / mid
    e2 = sum(v for _, _, v in emp_points[mid:]) / (len(emp_points) - mid)
    if e2 - e1 > 0.1:
        return "improving", None
    if e1 - e2 > 0.1:
        return "declining", None
    return "stable", None


def _summarize_call_entries(
    entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    ordered = sorted(
        entries,
        key=lambda e: (
            e["occ_utc"] is None,
            e["occ_utc"] or datetime.max.replace(tzinfo=UTC),
            e["sort_id"],
        ),
    )
    perfs = [e["perf"] for e in ordered]
    n = len(perfs)
    avg_empathy, emp_obs = _mean_or_none([p.agent.empathy_score for p in perfs])
    avg_talk_ratio, talk_obs = _mean_or_none([p.agent.talk_ratio for p in perfs])
    avg_formality, form_obs = _mean_or_none([p.agent.lexical_formality for p in perfs])
    avg_deesc, deesc_obs = _mean_or_none([p.agent.de_escalation_effectiveness for p in perfs])
    avg_qa, qa_obs = _mean_or_none([e.get("qa_score") for e in ordered])
    total_flags = sum(len(p.agent.compliance_flags) for p in perfs)

    trend, trend_reason = _compute_empathy_trend(
        [(e["occ_utc"], e["sort_id"], e["perf"]) for e in ordered]
    )
    observations = {
        "empathy_score": emp_obs,
        "talk_ratio": talk_obs,
        "lexical_formality": form_obs,
        "de_escalation_effectiveness": deesc_obs,
        "qa_score": qa_obs,
    }
    return {
        "call_count": n,
        "averages": {
            "empathy_score": avg_empathy,
            "talk_ratio": avg_talk_ratio,
            "lexical_formality": avg_formality,
            "de_escalation_effectiveness": avg_deesc,
            "qa_score": avg_qa,
        },
        "observations": observations,
        "denominators": {**observations, "calls": n},
        "total_compliance_flags": total_flags,
        "avg_flags_per_call": round(total_flags / n, 2) if n else None,
        "trend_empathy": trend,
        "trend_reason": trend_reason,
    }


def _dedup_key_sort_tuple(item: dict[str, Any]) -> tuple[int, str, int]:
    rev = item.get("revision")
    rev_num = int(rev) if isinstance(rev, int) and not isinstance(rev, bool) else 0
    updated_at = str(item.get("updated_at") or "")
    idx = int(item.get("_idx", 0))
    return (rev_num, updated_at, idx)


def aggregate_agent_performance(
    per_call_perfs: Sequence[CallAgentPerformance],
    agent_id: str | None = None,
    *,
    call_metadata: Sequence[dict[str, Any]] | None = None,
    from_ts: str | datetime | None = None,
    to_ts: str | datetime | None = None,
    verified_history: bool = False,
) -> dict[str, Any]:
    """Aggregate stats over per-call performances in chronological order."""
    from_utc = parse_aware_timestamp_utc(from_ts)
    to_utc = parse_aware_timestamp_utc(to_ts)
    if from_utc is not None and to_utc is not None and from_utc >= to_utc:
        raise ValueError("from timestamp must be earlier than to timestamp")

    if call_metadata is not None and len(call_metadata) != len(per_call_perfs):
        raise ValueError("call_metadata length must match per_call_perfs length")

    selection_source = "server_history" if verified_history else "submitted_selection"
    selection_warning = None if verified_history else "submitted_selection_not_verified_history"

    if not per_call_perfs:
        return {
            "agent_id": agent_id,
            "call_count": 0,
            "averages": {},
            "observations": {},
            "denominators": {"calls": 0},
            "total_compliance_flags": 0,
            "avg_flags_per_call": None,
            "trend_empathy": "insufficient_data",
            "trend_reason": "insufficient_observations",
            "by_call_type": {},
            "included_call_ids": [],
            "excluded_by_reason": {},
            "verified_history": verified_history,
            "selection_source": selection_source,
            "selection_warning": selection_warning,
            "method_version": _AGENT_AGG_METHOD_VERSION,
        }

    excluded_by_reason: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    if call_metadata is not None:
        by_cid: dict[str, dict[str, Any]] = {}
        anon_entries: list[dict[str, Any]] = []
        for idx, (perf, raw_meta) in enumerate(zip(per_call_perfs, call_metadata, strict=True)):
            meta = dict(raw_meta or {})
            cid_raw = meta.get("call_id") or meta.get("id")
            cid = str(cid_raw).strip() if cid_raw is not None and str(cid_raw).strip() else None
            row = {
                "perf": perf,
                "call_id": cid,
                "sort_id": cid or f"__idx_{idx:06d}",
                "occ_utc": _safe_parse_utc(meta.get("occurred_at")),
                "call_type": normalize_call_type(meta.get("call_type")),
                "qa_score": meta.get("qa_score"),
                "revision": meta.get("revision"),
                "updated_at": meta.get("updated_at"),
                "_idx": idx,
            }
            if cid is None:
                anon_entries.append(row)
                continue
            prev = by_cid.get(cid)
            if prev is None:
                by_cid[cid] = row
            else:
                excluded_by_reason["superseded_revision"] = (
                    excluded_by_reason.get("superseded_revision", 0) + 1
                )
                if _dedup_key_sort_tuple(row) > _dedup_key_sort_tuple(prev):
                    by_cid[cid] = row
        candidates = [*by_cid.values(), *anon_entries]
    else:
        candidates = [
            {
                "perf": perf,
                "call_id": None,
                "sort_id": f"__idx_{idx:06d}",
                "occ_utc": None,
                "call_type": None,
                "qa_score": None,
            }
            for idx, perf in enumerate(per_call_perfs)
        ]

    for row in candidates:
        occ_utc = row["occ_utc"]
        if from_utc is not None or to_utc is not None:
            if occ_utc is None:
                excluded_by_reason["missing_occurred_at"] = (
                    excluded_by_reason.get("missing_occurred_at", 0) + 1
                )
                continue
            if (from_utc is not None and occ_utc < from_utc) or (
                to_utc is not None and occ_utc >= to_utc
            ):
                excluded_by_reason["outside_time_range"] = (
                    excluded_by_reason.get("outside_time_range", 0) + 1
                )
                continue
        entries.append(row)

    ordered = sorted(
        entries,
        key=lambda e: (
            e["occ_utc"] is None,
            e["occ_utc"] or datetime.max.replace(tzinfo=UTC),
            e["sort_id"],
        ),
    )
    summary = _summarize_call_entries(ordered)

    by_type_buckets: dict[str, list[dict[str, Any]]] = {}
    for row in ordered:
        bucket = row["call_type"] or "unspecified"
        by_type_buckets.setdefault(bucket, []).append(row)
    by_call_type = {
        ctype: _summarize_call_entries(bucket_rows)
        for ctype, bucket_rows in sorted(by_type_buckets.items())
    }

    return {
        "agent_id": agent_id or "unknown",
        **summary,
        "by_call_type": by_call_type,
        "included_call_ids": [row["call_id"] for row in ordered if row["call_id"] is not None],
        "excluded_by_reason": excluded_by_reason,
        "verified_history": verified_history,
        "selection_source": selection_source,
        "selection_warning": selection_warning,
        "method_version": _AGENT_AGG_METHOD_VERSION,
        "computed_at": datetime.now(UTC).isoformat(),
    }


def _extract_stored_perf_and_qa(
    record: dict[str, Any],
    attr_meta: dict[str, Any] | None,
) -> tuple[CallAgentPerformance | None, float | None]:
    report = record.get("report")
    report_dict: dict[str, Any] = report if isinstance(report, dict) else {}
    raw_results = report_dict.get("results")
    results: dict[str, Any] = raw_results if isinstance(raw_results, dict) else {}

    perf: CallAgentPerformance | None = None
    if attr_meta and attr_meta.get("multi_agent"):
        intervals = attr_meta.get("intervals") or []
        transcript = record.get("transcript")
        segments = transcript.get("segments") if isinstance(transcript, dict) else None
        if isinstance(segments, list) and segments:
            timed_indices: list[int] = []
            for idx, seg in enumerate(segments):
                if not isinstance(seg, dict):
                    continue
                s_val = seg.get("start")
                e_val = seg.get("end")
                if (
                    isinstance(s_val, bool)
                    or isinstance(e_val, bool)
                    or not isinstance(s_val, int | float)
                    or not isinstance(e_val, int | float)
                    or float(e_val) <= float(s_val)
                ):
                    continue
                if any(
                    float(e_val) > float(iv["start_s"]) + 1e-6
                    and float(s_val) < float(iv["end_s"]) - 1e-6
                    for iv in intervals
                ):
                    timed_indices.append(idx)
            if timed_indices:
                sub_segs = [segments[i] for i in timed_indices]
                raw_role = results.get("role")
                role_block: dict[str, Any] = raw_role if isinstance(raw_role, dict) else {}
                role_map = (
                    role_block.get("roles") if isinstance(role_block.get("roles"), dict) else None
                )
                all_sent = report_dict.get("sentiment_results")
                sub_sent = (
                    [all_sent[i] for i in timed_indices]
                    if isinstance(all_sent, list) and len(all_sent) == len(segments)
                    else None
                )
                perf = compute_call_agent_performance(
                    sub_segs, role_map=role_map, sentiment_results=sub_sent
                )

    if perf is None:
        raw_ap = (
            results.get("agent_performance")
            or report_dict.get("agent_performance")
            or record.get("agent_performance")
        )
        if isinstance(raw_ap, dict):
            try:
                perf = CallAgentPerformance.model_validate(raw_ap)
            except Exception:
                perf = None

    qa_score: float | None = None
    raw_qa = results.get("qa") or results.get("compliance_qa") or report_dict.get("qa")
    if isinstance(raw_qa, dict) and raw_qa.get("status") != "not_evaluable":
        raw_val = raw_qa.get("overall_qa_score")
        if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
            qa_score = float(raw_val)

    return perf, qa_score


def aggregate_agent_history(
    records: Sequence[dict[str, Any]],
    agent_id: str,
    *,
    from_ts: str | datetime | None = None,
    to_ts: str | datetime | None = None,
    customer_id: str | None = None,
    call_type: str | None = None,
) -> dict[str, Any]:
    """Build verified, chronologically ordered agent history from stored CallStore records."""
    validated_agent = validate_agent_id(agent_id)
    if validated_agent is None:
        raise ValueError("agent_id is required")

    from_utc = parse_aware_timestamp_utc(from_ts)
    to_utc = parse_aware_timestamp_utc(to_ts)
    if from_utc is not None and to_utc is not None and from_utc >= to_utc:
        raise ValueError("from timestamp must be earlier than to timestamp")

    target_call_type = normalize_call_type(call_type)

    excluded_by_reason: dict[str, int] = {}
    excluded_individual: list[str] = []

    def _bump_reason(reason: str) -> None:
        excluded_by_reason[reason] = excluded_by_reason.get(reason, 0) + 1

    # Step 1: Select one latest valid revision per call_id.
    deduped: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            _bump_reason("missing_call_id")
            continue
        raw_cid = rec.get("id") or rec.get("call_id")
        cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else None
        if cid is None:
            _bump_reason("missing_call_id")
            continue
        candidate = {**rec, "_idx": idx}
        prev = deduped.get(cid)
        if prev is None:
            deduped[cid] = candidate
        else:
            _bump_reason("superseded_revision")
            if _dedup_key_sort_tuple(candidate) > _dedup_key_sort_tuple(prev):
                deduped[cid] = candidate

    # Deterministic iteration independent of filesystem scan order.
    included_entries: list[dict[str, Any]] = []
    for cid in sorted(deduped):
        rec = deduped[cid]
        if customer_id is not None and rec.get("customer_id") != customer_id:
            _bump_reason("wrong_customer")
            continue

        attributable, attr_reason, attr_meta = evaluate_call_attribution(rec, validated_agent)
        if not attributable:
            reason = attr_reason or "unverified_assignment"
            _bump_reason(reason)
            if reason in {
                "unknown_agent",
                "unverified_assignment",
                "multi_agent_unreliable_boundaries",
            }:
                excluded_individual.append(cid)
            continue

        rec_call_type = normalize_call_type(rec.get("call_type"))
        if target_call_type is not None and rec_call_type != target_call_type:
            _bump_reason("wrong_call_type")
            continue

        occ_utc = _safe_parse_utc(rec.get("occurred_at"))
        if from_utc is not None or to_utc is not None:
            if occ_utc is None:
                _bump_reason("missing_occurred_at")
                continue
            if (from_utc is not None and occ_utc < from_utc) or (
                to_utc is not None and occ_utc >= to_utc
            ):
                _bump_reason("outside_time_range")
                continue

        perf, qa_score = _extract_stored_perf_and_qa(rec, attr_meta)
        if perf is None:
            _bump_reason("missing_report")
            continue

        included_entries.append(
            {
                "call_id": cid,
                "sort_id": cid,
                "occ_utc": occ_utc,
                "call_type": rec_call_type,
                "perf": perf,
                "qa_score": qa_score,
            }
        )

    ordered = sorted(
        included_entries,
        key=lambda e: (
            e["occ_utc"] is None,
            e["occ_utc"] or datetime.max.replace(tzinfo=UTC),
            e["sort_id"],
        ),
    )
    summary = _summarize_call_entries(ordered)

    by_type_buckets: dict[str, list[dict[str, Any]]] = {}
    for row in ordered:
        bucket = row["call_type"] or "unspecified"
        by_type_buckets.setdefault(bucket, []).append(row)
    by_call_type = {
        ctype: _summarize_call_entries(bucket_rows)
        for ctype, bucket_rows in sorted(by_type_buckets.items())
    }

    return {
        "agent_id": validated_agent,
        "selection_source": "server_history",
        "verified_history": True,
        "customer_id": customer_id,
        "call_type": target_call_type,
        "time_range": {
            "from": from_utc.isoformat() if from_utc is not None else None,
            "to": to_utc.isoformat() if to_utc is not None else None,
            "interval": "half_open_utc",
        },
        "call_count": summary["call_count"],
        "included_count": summary["call_count"],
        "included_call_ids": [row["call_id"] for row in ordered],
        "excluded_count": sum(excluded_by_reason.values()),
        "excluded_by_reason": excluded_by_reason,
        "excluded_individual_call_ids": excluded_individual,
        "averages": summary["averages"],
        "observations": summary["observations"],
        "denominators": summary["denominators"],
        "total_compliance_flags": summary["total_compliance_flags"],
        "avg_flags_per_call": summary["avg_flags_per_call"],
        "trend_empathy": summary["trend_empathy"],
        "trend_reason": summary["trend_reason"],
        "by_call_type": by_call_type,
        "method_version": _AGENT_AGG_METHOD_VERSION,
        "computed_at": datetime.now(UTC).isoformat(),
    }


def aggregate_team_performance(
    per_call_perfs: list[CallAgentPerformance],
) -> dict[str, Any]:
    """Team-level rollup (benchmark source for individual agents)."""
    if not per_call_perfs:
        return {"team_call_count": 0, "method_version": _AGENT_AGG_METHOD_VERSION}
    base = aggregate_agent_performance(per_call_perfs, agent_id="TEAM")
    base["team_call_count"] = base.pop("call_count")
    base["team_averages"] = base.pop("averages")
    return base


__all__ = [
    "AgentMetrics",
    "CustomerMetrics",
    "CallAgentPerformance",
    "compute_call_agent_performance",
    "compute_compliance_flags",
    "compute_empathy_and_deescalation",
    "compute_intervention_count",
    "compute_lexical_formality",
    "compute_question_density",
    "compute_sentiment_variance",
    "compute_talk_ratios",
    "compute_turn_timing_dynamics",
    "count_questions_in_text",
    "aggregate_agent_history",
    "aggregate_agent_performance",
    "aggregate_team_performance",
]
