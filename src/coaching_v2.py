"""Verified coaching view assembler (`coaching_v2`) for coach review (PR 06 / AUD-24).

Separates verified LLM recommendations, factual rule-based observations,
verified evidence-backed strengths, conflicting signals, and explicit
limitations into a typed report block without fabricating advice or letting
unavailable local heuristics hide verified model recommendations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .analysis.deep_path import is_unavailable
from .core.models import Segment

COACHING_V2_METHOD_VERSION = "coaching_v2"
MAX_PRIMARY_RECOMMENDATIONS = 2
VERIFICATION_DISCLAIMER_SV = (
    "Verifierat citat bevisar textstöd i transkriptet, inte att modellens tolkning är riktig. "
    "Kräver coachgranskning."
)

_PRIORITY_ORDER: dict[str, int] = {"high": 0, "medium": 1, "low": 2}

_RULE_CATEGORY_MAP: dict[str, str] = {
    "low_empathy": "empathy",
    "high_effort": "effort",
    "compliance_flag": "compliance",
    "negative_trajectory": "trajectory",
}

_CRITERION_SV: dict[str, str] = {
    "greeting": "hälsning och öppning",
    "empathy": "empati och bemötande",
    "closing": "samtalsavslut",
    "documentation": "dokumentation",
    "resolution": "ärendehantering",
}


def _non_empty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _normalize_evidence_ref(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    turn_id = _non_empty_str(raw.get("turn_id"))
    quote = _non_empty_str(raw.get("quote") if "quote" in raw else raw.get("text"))
    if turn_id is None or quote is None:
        return None
    raw_role = str(raw.get("role") or raw.get("speaker_role") or "unknown").strip().lower()
    role = raw_role if raw_role in {"agent", "customer", "unknown"} else "unknown"
    timing_raw = str(raw.get("timing_source") or "").strip()
    if timing_raw not in {"word_timestamps", "segment_fallback", "missing"}:
        timing_raw = "segment_fallback" if raw.get("start") is not None else "missing"
    raw_indices = raw.get("segment_indices")
    seg_indices = (
        [int(idx) for idx in raw_indices if isinstance(idx, int) and not isinstance(idx, bool)]
        if isinstance(raw_indices, list)
        else []
    )
    if (
        not seg_indices
        and isinstance(raw.get("turn_index"), int)
        and not isinstance(raw.get("turn_index"), bool)
    ):
        seg_indices = [int(raw["turn_index"])]
    speaker_source = _non_empty_str(raw.get("speaker_source"))
    start_val = raw.get("start")
    end_val = raw.get("end")
    start = (
        float(start_val)
        if isinstance(start_val, int | float) and not isinstance(start_val, bool)
        else None
    )
    end = (
        float(end_val)
        if isinstance(end_val, int | float) and not isinstance(end_val, bool)
        else None
    )
    return {
        "turn_id": turn_id,
        "role": role,
        "quote": quote,
        "speaker_source": speaker_source,
        "start": start,
        "end": end,
        "timing_source": timing_raw,
        "segment_indices": seg_indices,
    }


def _segment_timing(
    seg_index: int | None, segments: Sequence[dict[str, Any] | Segment] | None
) -> tuple[str | None, float | None, float | None, str]:
    if seg_index is None or segments is None or not (0 <= seg_index < len(segments)):
        return None, None, None, "missing"
    seg = segments[seg_index]
    props = seg.get("properties") if isinstance(seg, dict) else getattr(seg, "properties", None)
    props_dict = props if isinstance(props, dict) else {}
    turn_id = _non_empty_str(props_dict.get("turn_id")) or f"t{seg_index + 1}"
    if props_dict.get("timing_known") is False:
        return turn_id, None, None, "missing"
    start_raw = seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", None)
    end_raw = seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", None)
    start = (
        float(start_raw)
        if isinstance(start_raw, int | float) and not isinstance(start_raw, bool)
        else None
    )
    end = (
        float(end_raw)
        if isinstance(end_raw, int | float) and not isinstance(end_raw, bool)
        else None
    )
    timing_source = "segment_fallback" if start is not None else "missing"
    return turn_id, start, end, timing_source


def _refs_from_spans(
    spans: Any,
    *,
    segments: Sequence[dict[str, Any] | Segment] | None = None,
    require_role: str | None = None,
    require_explicit_turn_id: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(spans, list):
        return []
    refs: list[dict[str, Any]] = []
    for sp in spans:
        if not isinstance(sp, dict):
            continue
        quote = _non_empty_str(sp.get("quote") if "quote" in sp else sp.get("text"))
        if quote is None:
            continue
        raw_role = str(sp.get("role") or sp.get("speaker_role") or "unknown").strip().lower()
        role = raw_role if raw_role in {"agent", "customer", "unknown"} else "unknown"
        if require_role is not None and role != require_role:
            continue
        explicit_tid = _non_empty_str(sp.get("turn_id"))
        raw_idx = sp.get("turn_index") if "turn_index" in sp else sp.get("segment_id")
        seg_index = (
            int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None
        )
        seg_tid, seg_start, seg_end, seg_timing = _segment_timing(seg_index, segments)
        if require_explicit_turn_id and explicit_tid is None:
            continue
        turn_id = (
            explicit_tid or seg_tid or (f"t{seg_index + 1}" if seg_index is not None else None)
        )
        if turn_id is None:
            continue
        start_val = sp.get("start")
        end_val = sp.get("end")
        start = (
            float(start_val)
            if isinstance(start_val, int | float) and not isinstance(start_val, bool)
            else seg_start
        )
        end = (
            float(end_val)
            if isinstance(end_val, int | float) and not isinstance(end_val, bool)
            else seg_end
        )
        timing_raw = str(sp.get("timing_source") or "").strip()
        if timing_raw not in {"word_timestamps", "segment_fallback", "missing"}:
            timing_raw = "segment_fallback" if start is not None else seg_timing
        seg_indices = [seg_index] if seg_index is not None else []
        refs.append(
            {
                "turn_id": turn_id,
                "role": role,
                "quote": quote,
                "speaker_source": _non_empty_str(sp.get("speaker_source")),
                "start": start,
                "end": end,
                "timing_source": timing_raw,
                "segment_indices": seg_indices,
            }
        )
    return refs


def _select_assessment(results: dict[str, Any], llm_dict: dict[str, Any]) -> dict[str, Any]:
    raw_assess = results.get("agent_assessment")
    llm_assess = llm_dict.get("agent_assessment")
    if isinstance(llm_assess, dict) and (
        not isinstance(raw_assess, dict) or raw_assess.get("source") == "local_rules_fas4.1"
    ):
        return llm_assess
    return raw_assess if isinstance(raw_assess, dict) else {}


def _find_criterion(qa: dict[str, Any], criterion_id: str) -> dict[str, Any] | None:
    for item in qa.get("criteria_results") or []:
        if isinstance(item, dict) and item.get("id") == criterion_id:
            return item
    return None


def _local_empathy_for_conflict(results: dict[str, Any]) -> float | None:
    agent_perf = results.get("agent_performance")
    if isinstance(agent_perf, dict):
        agent_obj = agent_perf.get("agent")
        if isinstance(agent_obj, dict) and agent_obj.get("status") != "not_evaluable":
            emp = agent_obj.get("empathy_score")
            if isinstance(emp, int | float) and not isinstance(emp, bool):
                return float(emp)
    local_assess = results.get("agent_assessment_local")
    if isinstance(local_assess, dict) and local_assess.get("status") not in {
        "not_applicable",
        "not_evaluable",
    }:
        emp = local_assess.get("empathy_score")
        if isinstance(emp, int | float) and not isinstance(emp, bool):
            return float(emp)
    return None


def build_coaching_v2(
    results: dict[str, Any],
    *,
    segments: Sequence[dict[str, Any] | Segment] | None = None,
    llm_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble verified coaching recommendations, rule observations, strengths, and conflicts."""
    safe_results = _as_dict(results)
    llm_dict = _as_dict(llm_result if isinstance(llm_result, dict) else safe_results.get("llm"))
    llm_meta = _as_dict(llm_dict.get("meta"))
    telemetry = _as_dict(safe_results.get("llm_telemetry"))
    assess = _select_assessment(safe_results, llm_dict)

    verified_candidates: list[dict[str, Any]] = []
    legacy_unverified_count = 0
    local_schema_rejected = 0

    raw_recs = assess.get("specific_coaching_recommendations")
    if isinstance(raw_recs, list):
        for rec in raw_recs:
            if not isinstance(rec, dict):
                local_schema_rejected += 1
                continue
            if rec.get("legacy_unverified") is True or rec.get("verified") is not True:
                legacy_unverified_count += 1
                continue
            category = _non_empty_str(rec.get("category"))
            observation = _non_empty_str(rec.get("observation"))
            exercise = _non_empty_str(rec.get("exercise"))
            follow_up_metric = _non_empty_str(rec.get("follow_up_metric"))
            priority = str(rec.get("priority") or "").strip().lower()
            if (
                category is None
                or observation is None
                or exercise is None
                or follow_up_metric is None
                or priority not in _PRIORITY_ORDER
            ):
                local_schema_rejected += 1
                continue

            raw_refs = rec.get("evidence_refs")
            norm_refs: list[dict[str, Any]] = []
            if isinstance(raw_refs, list) and raw_refs:
                refs_valid = True
                for raw_ref in raw_refs:
                    norm_ref = _normalize_evidence_ref(raw_ref)
                    if norm_ref is None:
                        refs_valid = False
                        break
                    norm_refs.append(norm_ref)
                if not refs_valid:
                    local_schema_rejected += 1
                    continue

            raw_range = rec.get("reviewed_range")
            norm_range = (
                [str(item).strip() for item in raw_range if _non_empty_str(item)]
                if isinstance(raw_range, list)
                else []
            )
            if not norm_refs and len(norm_range) != 2:
                local_schema_rejected += 1
                continue

            source = str(rec.get("source") or "llm").strip().lower()
            if source not in {"llm", "rule", "human"}:
                source = "llm"
            review_status = str(rec.get("review_status") or "pending").strip().lower()
            if review_status not in {"pending", "accepted", "modified", "rejected"}:
                review_status = "pending"

            verified_candidates.append(
                {
                    "category": category,
                    "priority": priority,
                    "observation": observation,
                    "evidence_refs": norm_refs,
                    "reviewed_range": norm_range,
                    "alternative": _non_empty_str(rec.get("alternative")),
                    "potential_impact": _non_empty_str(rec.get("potential_impact")),
                    "exercise": exercise,
                    "follow_up_metric": follow_up_metric,
                    "source": source,
                    "review_status": review_status,
                    "verified": True,
                    "verification_note": _non_empty_str(rec.get("verification_note"))
                    or "text_support_verified_interpretation_requires_coach_review",
                }
            )

    sorted_verified = [
        item
        for _, item in sorted(
            enumerate(verified_candidates),
            key=lambda pair: (_PRIORITY_ORDER.get(pair[1]["priority"], 9), pair[0]),
        )
    ]
    verified_llm_recommendations = [
        {"id": f"llm-{idx}", **item} for idx, item in enumerate(sorted_verified, start=1)
    ]

    # Rejection counts & reason codes (never expose raw rejected quotes)
    assess_rejected_raw = assess.get("rejected_recommendations")
    assess_rejected_reasons: list[str] = []
    assess_rejected_count = 0
    if isinstance(assess_rejected_raw, list):
        assess_rejected_count = len(assess_rejected_raw)
        for entry in assess_rejected_raw:
            if isinstance(entry, dict) and _non_empty_str(entry.get("reason")):
                assess_rejected_reasons.append(str(entry["reason"]).strip())
    telemetry_rejected_count = int(telemetry.get("rejected_recommendations_count") or 0)
    telemetry_reasons = [
        str(r).strip() for r in (telemetry.get("rejection_reasons") or []) if _non_empty_str(r)
    ]
    rejected_llm_count = (
        max(assess_rejected_count, telemetry_rejected_count) + local_schema_rejected
    )
    rejected_llm_reasons = sorted(
        {
            *assess_rejected_reasons,
            *telemetry_reasons,
            *(["invalid_verified_coaching_schema"] if local_schema_rejected > 0 else []),
        }
    )

    limitations: list[dict[str, Any]] = []
    local_observations: list[dict[str, Any]] = []

    raw_ac = safe_results.get("actionable_coaching")
    if is_unavailable(raw_ac):
        local_coaching_status = "unavailable"
        limitations.append(
            {
                "code": "local_coaching_unavailable",
                "message": (
                    "Lokal coaching-analys är otillgänglig eller hoppades över (ärlig degradering). "
                    "Verifierade modellråd visas separat."
                ),
                "source": "rule",
            }
        )
    elif (
        isinstance(raw_ac, dict)
        and isinstance(raw_ac.get("coaching_insights"), list)
        and raw_ac["coaching_insights"]
    ):
        local_coaching_status = "available"
        for idx, ins in enumerate(raw_ac["coaching_insights"], start=1):
            if not isinstance(ins, dict):
                continue
            rule_id = _non_empty_str(ins.get("rule_id")) or f"rule_{idx}"
            prio = str(ins.get("priority") or "medium").strip().lower()
            if prio not in _PRIORITY_ORDER:
                prio = "medium"
            rec_text = (
                _non_empty_str(ins.get("recommendation"))
                or _non_empty_str(ins.get("observation"))
                or rule_id
            )
            local_observations.append(
                {
                    "id": f"rule-ac-{idx}",
                    "rule_id": rule_id,
                    "category": _RULE_CATEGORY_MAP.get(rule_id, "general"),
                    "priority": prio,
                    "observation": rec_text,
                    "evidence_refs": [],
                    "source": "rule",
                    "review_status": "pending",
                }
            )
    else:
        local_coaching_status = "empty"

    qa = _as_dict(safe_results.get("qa"))
    closing_crit = _find_criterion(qa, "closing") if qa else None

    if (
        qa.get("resolution_status") == "pending"
        and qa.get("resolution_owner") is True
        and qa.get("resolution_timeframe") is False
    ):
        closing_refs = _refs_from_spans(
            (closing_crit or {}).get("evidence_spans"), segments=segments
        )
        local_observations.append(
            {
                "id": "rule-qa-pending-timeframe",
                "rule_id": "pending_missing_timeframe",
                "category": "ownership",
                "priority": "high",
                "observation": "Öppet ärende har ansvarig men saknar konkret tidsram i avslutet.",
                "evidence_refs": closing_refs,
                "source": "rule",
                "review_status": "pending",
            }
        )
    elif isinstance(closing_crit, dict) and closing_crit.get("status") == "failed":
        closing_refs = _refs_from_spans(closing_crit.get("evidence_spans"), segments=segments)
        local_observations.append(
            {
                "id": "rule-qa-closing-failed",
                "rule_id": "qa_closing_failed",
                "category": "closing",
                "priority": "medium",
                "observation": "Samtalsavslutet uppfyller inte kvalitetskriteriet och bör granskas.",
                "evidence_refs": closing_refs,
                "source": "rule",
                "review_status": "pending",
            }
        )

    active_listening = _as_dict(safe_results.get("active_listening"))
    if active_listening.get("review_overlap") is True:
        local_observations.append(
            {
                "id": "rule-overlap-review",
                "rule_id": "overlap_review_needed",
                "category": "listening",
                "priority": "low",
                "observation": (
                    "Överlappande tal identifierades — granska manuellt "
                    "(ingen automatisk poängsänkning)."
                ),
                "evidence_refs": [],
                "source": "rule",
                "review_status": "pending",
            }
        )

    agent_perf = _as_dict(safe_results.get("agent_performance"))
    agent_obj = _as_dict(agent_perf.get("agent"))
    comp_flags = [
        str(flag).strip()
        for flag in (agent_obj.get("compliance_flags") or [])
        if _non_empty_str(flag)
    ]
    if comp_flags and not any(obs["rule_id"] == "compliance_flag" for obs in local_observations):
        local_observations.append(
            {
                "id": "rule-agent-compliance",
                "rule_id": "agent_compliance_flag",
                "category": "compliance",
                "priority": "high",
                "observation": f"Flaggade efterlevnadspunkter att följa upp: {', '.join(comp_flags)}.",
                "evidence_refs": [],
                "source": "rule",
                "review_status": "pending",
            }
        )

    llm_used = (
        bool(llm_dict.get("llm_used"))
        or bool(llm_meta.get("llm_used"))
        or int(telemetry.get("llm_calls") or 0) > 0
        or bool(verified_llm_recommendations)
    )
    fallback_reason = _non_empty_str(llm_meta.get("llm_fallback_reason")) or ""

    # Concrete strengths ONLY when verified agent evidence spans exist (never fabricated).
    strengths: list[dict[str, Any]] = []
    llm_strength_texts = [
        str(s).strip() for s in (assess.get("strengths") or []) if _non_empty_str(s)
    ]
    assess_agent_refs = _refs_from_spans(
        assess.get("evidence_spans"),
        segments=segments,
        require_role="agent",
        require_explicit_turn_id=True,
    )
    if (
        llm_used
        and assess.get("source") != "local_rules_fas4.1"
        and llm_strength_texts
        and assess_agent_refs
    ):
        for idx, text in enumerate(llm_strength_texts[:2], start=1):
            strengths.append(
                {
                    "id": f"strength-llm-{idx}",
                    "description": text,
                    "source": "llm",
                    "review_status": "pending",
                    "evidence_refs": assess_agent_refs[:2],
                }
            )
    elif qa:
        passed_criteria: list[dict[str, Any]] = []
        raw_criteria = [c for c in (qa.get("criteria_results") or []) if isinstance(c, dict)]
        preferred_ids = ("empathy", "closing", "greeting")
        ordered_criteria = [
            c for cid in preferred_ids for c in raw_criteria if c.get("id") == cid
        ] + [c for c in raw_criteria if c.get("id") not in preferred_ids]
        for crit in ordered_criteria:
            if crit.get("status") != "passed":
                continue
            crit_refs = _refs_from_spans(
                crit.get("evidence_spans"),
                segments=segments,
                require_role="agent",
            )
            if crit_refs:
                passed_criteria.append({"crit": crit, "refs": crit_refs})
                break
        if passed_criteria:
            first = passed_criteria[0]
            crit = first["crit"]
            cid = str(crit.get("id") or "kriterium")
            label_sv = _CRITERION_SV.get(cid) or _non_empty_str(crit.get("description")) or cid
            strengths.append(
                {
                    "id": "strength-rule-1",
                    "description": f"Observerad styrka med textstöd: {label_sv}.",
                    "source": "rule",
                    "review_status": "pending",
                    "evidence_refs": first["refs"][:2],
                }
            )

    # Conflicting signals requiring coach review
    conflicting_signals: list[dict[str, Any]] = []
    local_emp = _local_empathy_for_conflict(safe_results)
    llm_assess_obj = (
        llm_dict.get("agent_assessment")
        if isinstance(llm_dict.get("agent_assessment"), dict)
        else None
    )
    llm_emp_raw = llm_assess_obj.get("empathy_score") if llm_assess_obj else None
    if (
        llm_used
        and local_emp is not None
        and isinstance(llm_emp_raw, int | float)
        and not isinstance(llm_emp_raw, bool)
        and abs(float(llm_emp_raw) - local_emp) >= 0.35
    ):
        conflicting_signals.append(
            {
                "code": "empathy_local_vs_llm_divergence",
                "summary": (
                    f"Stor skillnad mellan lokal empatisignal ({local_emp:.2f}) och "
                    f"modellbedömning ({float(llm_emp_raw):.2f})."
                ),
                "signals": [
                    "agent_performance.empathy_score",
                    "llm.agent_assessment.empathy_score",
                ],
                "requires_coach_review": True,
            }
        )

    journey = _as_dict(safe_results.get("multi_turn_journey"))
    res_prob = _as_dict(safe_results.get("resolution_probability"))
    if (qa.get("resolution_status") == "unresolved" and journey.get("resolved") is True) or (
        qa.get("resolution_status") == "confirmed_resolved"
        and res_prob.get("resolution_status") == "unresolved"
    ):
        conflicting_signals.append(
            {
                "code": "resolution_vs_journey_conflict",
                "summary": "QA-avslut och samtalsresa ger motstridiga besked om ärendet löstes.",
                "signals": ["qa.resolution_status", "multi_turn_journey.resolved"],
                "requires_coach_review": True,
            }
        )

    derived = _as_dict(safe_results.get("derived_call_sentiment"))
    if qa.get("passed") is False and str(derived.get("label") or "").lower() in {
        "positiv",
        "positive",
    }:
        conflicting_signals.append(
            {
                "code": "sentiment_vs_qa_conflict",
                "summary": "Övergripande positivt sentiment trots underkänt QA-kriterium.",
                "signals": ["derived_call_sentiment.label", "qa.passed"],
                "requires_coach_review": True,
            }
        )

    overrides = safe_results.get("override_provenance")
    if isinstance(overrides, list) and any(
        isinstance(ov, dict) and ov.get("channel_diversity_ok") is False for ov in overrides
    ):
        conflicting_signals.append(
            {
                "code": "override_low_channel_diversity",
                "summary": "Lokal analys och LLM-överskrivning delar samma lexikala felrisk.",
                "signals": ["override_provenance.channel_diversity_ok"],
                "requires_coach_review": True,
            }
        )

    if rejected_llm_count > 0:
        reason_text = ", ".join(rejected_llm_reasons) if rejected_llm_reasons else "evidenskontroll"
        limitations.append(
            {
                "code": "rejected_llm_recommendations",
                "message": (
                    f"{rejected_llm_count} modellförslag avvisades av evidenskontrollen "
                    f"({reason_text})."
                ),
                "source": "llm",
            }
        )

    if legacy_unverified_count > 0:
        limitations.append(
            {
                "code": "legacy_unverified_recommendations",
                "message": (
                    f"{legacy_unverified_count} äldre modellförslag saknar PR 04-verifiering "
                    "och visas därför inte som verifierade råd."
                ),
                "source": "system",
            }
        )

    if not llm_used and not verified_llm_recommendations and legacy_unverified_count == 0:
        if fallback_reason in {"llm_disabled", "llm_blocked"}:
            msg = "LLM-analys är avstängd eller blockerad; endast lokala observationer visas."
        elif fallback_reason == "ccp_failed":
            msg = "LLM-analys kördes inte eftersom kvalitetskontrollen (CCP) blockerade djupanalys."
        elif fallback_reason in {"no_credentials", "missing_api_key"}:
            msg = "LLM-analys är inte konfigurerad (saknar API-nyckel)."
        elif fallback_reason in {"llm_error", "llm_error_or_disabled"}:
            msg = "LLM-analys misslyckades; inga modellråd skapades."
        else:
            msg = "LLM-analys kördes inte för detta samtal."
        limitations.append(
            {
                "code": "llm_disabled_or_not_used",
                "message": msg,
                "source": "system",
            }
        )

    if qa.get("status") == "not_evaluable" or agent_obj.get("status") == "not_evaluable":
        limitations.append(
            {
                "code": "qa_not_evaluable",
                "message": "Delar av samtalets QA eller telefonistmått är ej bedömbara på grund av otillräckligt underlag.",
                "source": "rule",
            }
        )

    if verified_llm_recommendations:
        llm_status = "verified"
    elif legacy_unverified_count > 0:
        llm_status = "legacy_unverified"
    elif not llm_used:
        llm_status = (
            "unavailable"
            if fallback_reason
            in {
                "llm_error",
                "llm_error_or_disabled",
                "ccp_failed",
                "no_credentials",
                "missing_api_key",
            }
            else "disabled"
        )
    else:
        llm_status = "no_verified_recs"

    return {
        "method_version": COACHING_V2_METHOD_VERSION,
        "max_primary_recommendations": MAX_PRIMARY_RECOMMENDATIONS,
        "llm_used": llm_used,
        "llm_status": llm_status,
        "local_coaching_status": local_coaching_status,
        "rejected_llm_count": rejected_llm_count,
        "rejected_llm_reasons": rejected_llm_reasons,
        "legacy_unverified_count": legacy_unverified_count,
        "verification_disclaimer": VERIFICATION_DISCLAIMER_SV,
        "verified_llm_recommendations": verified_llm_recommendations,
        "local_observations": local_observations,
        "strengths": strengths,
        "conflicting_signals": conflicting_signals,
        "limitations": limitations,
    }
