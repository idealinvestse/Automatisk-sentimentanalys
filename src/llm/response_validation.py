"""Domain and verified-turn evidence validation for LLM outputs (PR 04 / AUD-22..23)."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from ..core.errors import LLMError
from ..core.models import Segment
from ..core.word_turns import build_verified_turn_view
from .schemas import CoachingRecommendationV2

logger = logging.getLogger(__name__)

_TASK_FIELDS = {
    "trajectory": "trajectory",
    "refined_aspects": "refined_aspects",
    "root_cause": "root_cause",
    "actionable_summary": "actionable_summary",
    "agent_assessment": "agent_assessment",
    "agent_assessment_detailed": "agent_assessment",
    "emotion_trajectory": "emotion_trajectory",
}

VALIDATION_METHOD_VERSION = "llm_evidence_v2"


def normalize_quote_for_match(text: str) -> str:
    """Agreed normalization only: Unicode NFC, collapsed whitespace, casefold."""
    nfc = unicodedata.normalize("NFC", str(text or ""))
    return re.sub(r"\s+", " ", nfc.strip()).casefold()


def _segment_texts(segments: Sequence[dict[str, Any]] | Sequence[Segment]) -> list[str]:
    values: list[str] = []
    for segment in segments:
        text = segment.get("text", "") if isinstance(segment, dict) else segment.text
        values.append(normalize_quote_for_match(str(text)))
    return values


def _has_speaker_context(
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None,
) -> bool:
    if role_map:
        return True
    for seg in segments or ():
        sp = seg.get("speaker") if isinstance(seg, dict) else getattr(seg, "speaker", None)
        if isinstance(sp, str) and sp.strip() and sp.strip().upper() != "UNKNOWN":
            return True
    return False


def _build_turn_lookup(
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, dict[str, Any]]]]:
    view = build_verified_turn_view(list(segments or ()), role_map=role_map)
    ordered = [dict(t) for t in (view.get("turns") or []) if isinstance(t, dict)]
    by_id = {str(t["turn_id"]): (idx, t) for idx, t in enumerate(ordered)}
    return ordered, by_id


def verify_evidence_ref(
    ref: dict[str, Any],
    *,
    ordered_turns: Sequence[dict[str, Any]],
    turns_by_id: dict[str, tuple[int, dict[str, Any]]],
    expected_revision: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify a quote reference against verified speaker turns and derive server metadata."""
    if not isinstance(ref, dict):
        return None, "invalid_evidence_ref_type"

    if (
        expected_revision is not None
        and ref.get("report_revision") is not None
        and str(ref.get("report_revision")) != str(expected_revision)
    ):
        return None, "report_revision_mismatch"

    raw_quote = ref.get("quote") if "quote" in ref else ref.get("text")
    if not isinstance(raw_quote, str) or not normalize_quote_for_match(raw_quote):
        return None, "empty_quote"
    norm_quote = normalize_quote_for_match(raw_quote)

    raw_tid = ref.get("turn_id")
    raw_seg_id = ref.get("segment_id", ref.get("turn_index"))
    turn: dict[str, Any] | None = None

    if raw_tid is not None:
        tid = str(raw_tid).strip()
        found = turns_by_id.get(tid)
        if found is None:
            return None, "unknown_turn_id"
        _, cand = found
        if norm_quote not in normalize_quote_for_match(str(cand.get("text") or "")):
            return None, "quote_not_found_in_turn"
        turn = cand
    elif isinstance(raw_seg_id, int) and not isinstance(raw_seg_id, bool):
        seg_candidates = [
            t
            for t in ordered_turns
            if raw_seg_id in (t.get("segment_indices") or [])
            and norm_quote in normalize_quote_for_match(str(t.get("text") or ""))
        ]
        if not seg_candidates:
            return None, "quote_not_found_in_turn"
        if len(seg_candidates) > 1:
            return None, "ambiguous_quote"
        turn = seg_candidates[0]
    else:
        all_candidates = [
            t
            for t in ordered_turns
            if norm_quote in normalize_quote_for_match(str(t.get("text") or ""))
        ]
        if not all_candidates:
            return None, "quote_not_found_in_turn"
        if len(all_candidates) > 1:
            return None, "ambiguous_quote"
        turn = all_candidates[0]

    eff_role = str(turn.get("effective_role") or "unknown")
    if not turn.get("verified_individual") or eff_role not in {"agent", "customer"}:
        return None, "insufficient_speaker_support"

    claimed_role = ref.get("role") if ref.get("role") is not None else ref.get("speaker_role")
    if claimed_role is not None:
        cl = str(claimed_role).strip().lower()
        if cl not in {"agent", "customer"} or cl != eff_role:
            return None, "wrong_speaker_role"

    t_src = str(turn.get("timing_source") or "missing")
    if t_src not in {"word_timestamps", "segment_fallback", "missing"}:
        t_src = "missing"

    canonical = {
        "turn_id": str(turn["turn_id"]),
        "role": eff_role,
        "quote": raw_quote.strip(),
        "speaker_source": turn.get("speaker_source"),
        "start": turn.get("start"),
        "end": turn.get("end"),
        "timing_source": t_src,
        "segment_indices": [int(idx) for idx in (turn.get("segment_indices") or [])],
    }
    return canonical, None


def validate_coaching_recommendations(
    raw_recs: Any,
    *,
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
    report_revision: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate CoachingRecommendationV2 entries independently against verified turns."""
    ordered_turns, turns_by_id = _build_turn_lookup(segments, role_map=role_map)
    if not isinstance(raw_recs, list):
        return [], [{"index": 0, "reason": "invalid_recommendations_container"}]

    has_verified_agent = any(
        bool(t.get("verified_individual")) and t.get("effective_role") == "agent"
        for t in ordered_turns
    )

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_recs):
        if not isinstance(item, dict) or not item:
            rejected.append({"index": idx, "reason": "empty_or_invalid_recommendation"})
            continue

        try:
            rec_model = CoachingRecommendationV2.model_validate(item)
        except ValidationError:
            rejected.append({"index": idx, "reason": "schema_validation_failed"})
            continue

        raw_refs = item.get("evidence_refs") or []
        verified_refs: list[dict[str, Any]] = []
        fail_reason: str | None = None

        if raw_refs:
            for ref in raw_refs:
                canon, err = verify_evidence_ref(
                    ref,
                    ordered_turns=ordered_turns,
                    turns_by_id=turns_by_id,
                    expected_revision=report_revision,
                )
                if err is not None or canon is None:
                    fail_reason = err or "invalid_evidence_ref"
                    break
                verified_refs.append(canon)
            if fail_reason is not None:
                rejected.append({"index": idx, "reason": fail_reason})
                continue
            if not any(r["role"] == "agent" for r in verified_refs):
                rejected.append(
                    {"index": idx, "reason": "customer_only_evidence_for_agent_coaching"}
                )
                continue
        else:
            r_range = list(rec_model.reviewed_range)
            if len(r_range) != 2 or r_range[0] not in turns_by_id or r_range[1] not in turns_by_id:
                rejected.append({"index": idx, "reason": "invalid_omission_range"})
                continue
            s_pos, _ = turns_by_id[r_range[0]]
            e_pos, _ = turns_by_id[r_range[1]]
            if s_pos > e_pos:
                rejected.append({"index": idx, "reason": "invalid_omission_range"})
                continue
            window = ordered_turns[s_pos : e_pos + 1]
            has_verified_in_range = any(
                bool(t.get("verified_individual"))
                and t.get("effective_role") in {"agent", "customer"}
                for t in window
            )
            if not has_verified_agent or not has_verified_in_range:
                rejected.append({"index": idx, "reason": "insufficient_speaker_support"})
                continue

        dumped = rec_model.model_dump()
        dumped["evidence_refs"] = verified_refs
        dumped["source"] = "llm"
        dumped["review_status"] = "pending"
        dumped["verified"] = True
        dumped["verification_note"] = "text_support_verified_interpretation_requires_coach_review"
        accepted.append(dumped)

    if rejected:
        logger.warning(
            "Rejected %d LLM coaching recommendation(s); accepted=%d reasons=%s",
            len(rejected),
            len(accepted),
            [r["reason"] for r in rejected],
        )
    return accepted, rejected


def validate_qa_llm_judgment(
    data: Any,
    *,
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
    target_role: str = "agent",
    expected_revision: str | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]], str | None]:
    """Verify a QA criterion LLM judgment against redacted verified speaker turns."""
    if not isinstance(data, dict):
        return False, [], [], "invalid_qa_judgment_schema"

    raw_score = data.get("score")
    raw_passed = data.get("passed")
    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
        return False, [], [], "invalid_qa_judgment_schema"
    if not (0.0 <= float(raw_score) <= 1.0) or not isinstance(raw_passed, bool):
        return False, [], [], "invalid_qa_judgment_schema"

    ordered_turns, turns_by_id = _build_turn_lookup(segments, role_map=role_map)

    refs_to_check: list[dict[str, Any]] = []
    raw_refs = data.get("evidence_refs")
    raw_ev = data.get("evidence")
    if isinstance(raw_refs, list) and raw_refs:
        for item in raw_refs[:5]:
            if isinstance(item, dict):
                refs_to_check.append(item)
            else:
                return False, [], [], "invalid_qa_evidence_ref"
    elif isinstance(raw_ev, list) and raw_ev:
        for item in raw_ev[:5]:
            if isinstance(item, str) and item.strip():
                refs_to_check.append({"quote": item.strip(), "role": target_role})
            elif isinstance(item, dict):
                refs_to_check.append(item)
            else:
                return False, [], [], "empty_quote"
    else:
        return False, [], [], "missing_evidence"

    verified_quotes: list[str] = []
    verified_spans: list[dict[str, Any]] = []
    for ref in refs_to_check:
        canon, err = verify_evidence_ref(
            ref,
            ordered_turns=ordered_turns,
            turns_by_id=turns_by_id,
            expected_revision=expected_revision,
        )
        if err is not None or canon is None:
            return False, [], [], err or "invalid_evidence_ref"
        seg_indices = canon.get("segment_indices") or []
        seg_idx = seg_indices[0] if seg_indices else None
        verified_quotes.append(str(canon["quote"]))
        verified_spans.append(
            {
                "text": str(canon["quote"])[:200],
                "speaker_role": canon["role"],
                "turn_id": canon["turn_id"],
                "turn_index": seg_idx,
                "segment_id": seg_idx,
                "start": canon["start"],
                "end": canon["end"],
            }
        )

    if not any(sp["speaker_role"] == target_role for sp in verified_spans):
        return False, [], [], "wrong_speaker_role"

    return True, verified_quotes, verified_spans, None


def _evidence_span_lists(
    value: Any, *, skip_key: str | None = "specific_coaching_recommendations"
) -> list[tuple[list[dict[str, Any]], str]]:
    """Collect (list_container, key_name) pairs holding raw EvidenceSpan-like dicts."""
    containers: list[tuple[list[dict[str, Any]], str]] = []
    if isinstance(value, dict):
        for k, child in value.items():
            if k == skip_key or k == "rejected_recommendations":
                continue
            if k in {"evidence", "evidence_spans"} and isinstance(child, list):
                containers.append((child, k))
            else:
                containers.extend(_evidence_span_lists(child, skip_key=skip_key))
    elif isinstance(value, list):
        for child in value:
            containers.extend(_evidence_span_lists(child, skip_key=skip_key))
    return containers


def _validate_legacy_unlabeled_span(item: dict[str, Any], texts: Sequence[str]) -> bool:
    evidence = normalize_quote_for_match(str(item.get("text") or ""))
    if not evidence:
        return False
    segment_id = item.get("segment_id", item.get("turn_index"))
    if isinstance(segment_id, int) and 0 <= segment_id < len(texts):
        return evidence in texts[segment_id]
    matches = [index for index, text in enumerate(texts) if evidence in text]
    if len(matches) != 1:
        return False
    item["segment_id"] = matches[0]
    item["turn_index"] = matches[0]
    return True


def validate_call_llm_response(
    result: dict[str, Any],
    *,
    tasks: list[str],
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
    report_revision: str | None = None,
    drop_invalid_evidence_spans: bool = False,
) -> dict[str, Any]:
    """Validate requested tasks, verified coaching recs, and transcript evidence spans."""
    missing = sorted(
        {
            field
            for task in tasks
            if (field := _TASK_FIELDS.get(task)) is not None and field not in result
        }
    )
    if missing:
        raise LLMError(
            "LLM response omitted requested analysis tasks",
            error_code="llm_task_coverage_failed",
            details={"missing_fields": missing},
        )

    ordered_turns, turns_by_id = _build_turn_lookup(segments, role_map=role_map)
    speaker_ctx = _has_speaker_context(segments, role_map)
    texts = _segment_texts(segments)

    # 1) Validate coaching recommendations strictly & independently
    assess = result.get("agent_assessment")
    if isinstance(assess, dict) and "specific_coaching_recommendations" in assess:
        accepted_recs, rejected_recs = validate_coaching_recommendations(
            assess.get("specific_coaching_recommendations"),
            segments=segments,
            role_map=role_map,
            report_revision=report_revision,
        )
        assess["specific_coaching_recommendations"] = accepted_recs
        assess["rejected_recommendations"] = rejected_recs
        assess["validation_method_version"] = VALIDATION_METHOD_VERSION
    elif isinstance(assess, dict):
        assess.setdefault("validation_method_version", VALIDATION_METHOD_VERSION)

    # 2) Validate EvidenceSpan lists across remaining holistic fields
    invalid: list[dict[str, Any]] = []
    for container, _key_name in _evidence_span_lists(result):
        kept: list[Any] = []
        for item in container:
            if not isinstance(item, dict):
                invalid.append({"reason": "invalid_evidence_ref_type"})
                if not drop_invalid_evidence_spans:
                    kept.append(item)
                continue

            requires_turn_verification = (
                speaker_ctx
                or item.get("turn_id") is not None
                or item.get("speaker_role") is not None
                or item.get("role") is not None
            )
            if requires_turn_verification:
                canon, err = verify_evidence_ref(
                    item,
                    ordered_turns=ordered_turns,
                    turns_by_id=turns_by_id,
                    expected_revision=report_revision,
                )
                if err is not None or canon is None:
                    invalid.append({"reason": err or "invalid_evidence_ref"})
                    if not drop_invalid_evidence_spans:
                        kept.append(item)
                    continue
                seg_indices = canon.get("segment_indices") or []
                seg_idx = seg_indices[0] if seg_indices else None
                item["turn_id"] = canon["turn_id"]
                item["speaker_role"] = canon["role"]
                item["turn_index"] = seg_idx
                item["segment_id"] = seg_idx
                item["start"] = canon["start"]
                item["end"] = canon["end"]
                kept.append(item)
            else:
                if _validate_legacy_unlabeled_span(item, texts):
                    seg_id = item.get("segment_id")
                    if isinstance(seg_id, int) and 0 <= seg_id < len(segments):
                        src = segments[seg_id]
                        src_start = (
                            src.get("start")
                            if isinstance(src, dict)
                            else getattr(src, "start", None)
                        )
                        src_end = (
                            src.get("end") if isinstance(src, dict) else getattr(src, "end", None)
                        )
                        if src_start is not None or "start" in item:
                            item["start"] = src_start
                        if src_end is not None or "end" in item:
                            item["end"] = src_end
                    kept.append(item)
                else:
                    invalid.append({"reason": "quote_not_found_in_turn"})
                    if not drop_invalid_evidence_spans:
                        kept.append(item)
        if drop_invalid_evidence_spans:
            container[:] = kept

    if invalid and not drop_invalid_evidence_spans:
        raise LLMError(
            "LLM response contained invalid or unverified transcript evidence",
            error_code="llm_evidence_validation_failed",
            details={
                "invalid_reasons": [i["reason"] for i in invalid[:10]],
                "invalid_count": len(invalid),
            },
        )
    if invalid and drop_invalid_evidence_spans:
        logger.warning(
            "Dropped %d unverified holistic evidence span(s) reasons=%s",
            len(invalid),
            [i["reason"] for i in invalid[:10]],
        )

    return result
