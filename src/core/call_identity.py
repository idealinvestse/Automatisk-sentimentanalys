"""Server-controlled agent identity, timezone-aware timestamps, and attribution rules."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CALL_TYPE_RE = re.compile(r"^[a-z0-9åäö][a-z0-9åäö._-]{0,63}$")
SPEAKER_LABEL_RE = re.compile(r"^(?:speaker|talare|spk)[_\-\s]?\d+$", re.IGNORECASE)

DISALLOWED_AGENT_IDS = frozenset(
    {
        "okänd",
        "okand",
        "unknown",
        "unassigned",
        "ej_tilldelad",
        "none",
        "null",
        "n/a",
        "na",
        "agent",
        "customer",
        "kund",
        "coach",
        "operator",
        "team",
    }
)

ASSIGNMENT_SOURCES = frozenset(
    {
        "none",
        "operator_manual",
        "metadata_import",
        "cti_import",
        "filename_rule",
        "unverified_hint",
    }
)

VERIFIED_ASSIGNMENT_SOURCES = frozenset(
    {
        "operator_manual",
        "metadata_import",
        "cti_import",
        "filename_rule",
    }
)

ASSIGNMENT_STATUSES = frozenset(
    {
        "verified",
        "unverified",
        "unknown",
        "multi_agent_ambiguous",
    }
)


def validate_agent_id(raw: str | None) -> str | None:
    """Validate a canonical agent identifier, rejecting names, speaker labels, and placeholders."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("agent_id must be a string")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("agent_id must not be empty")
    if cleaned.lower() in DISALLOWED_AGENT_IDS:
        raise ValueError(f"Disallowed placeholder agent_id: {cleaned!r}")
    if SPEAKER_LABEL_RE.match(cleaned):
        raise ValueError(f"Diarization speaker label cannot be used as agent_id: {cleaned!r}")
    if not AGENT_ID_RE.match(cleaned):
        raise ValueError(
            "agent_id must be 1-64 chars: alphanumeric start, then letters, digits, . _ -"
        )
    return cleaned


def parse_aware_timestamp_utc(raw: str | datetime | None) -> datetime | None:
    """Parse an ISO-8601 timestamp with explicit timezone offset and convert to UTC."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("Timestamp must include an explicit timezone offset")
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("Timestamp must include an explicit timezone offset") from exc
    else:
        raise ValueError("Timestamp must include an explicit timezone offset")

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamp must include an explicit timezone offset")
    return dt.astimezone(UTC)


def normalize_call_type(raw: str | None) -> str | None:
    """Normalize and validate an optional call_type slug (blank returns None)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("call_type must be a string")
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if not CALL_TYPE_RE.match(cleaned):
        raise ValueError(
            "call_type must be 1-64 chars: lowercase alphanumeric/åäö start, then letters, digits, . _ -"
        )
    return cleaned


def _parse_nonneg_finite(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite non-negative number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return num


def validate_agent_intervals(
    intervals: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Validate and normalize per-call agent attribution intervals."""
    if not intervals:
        return []
    normalized: list[dict[str, Any]] = []
    for item in intervals:
        raw_dict = (
            item.model_dump()
            if hasattr(item, "model_dump")
            else dict(item)
            if isinstance(item, dict)
            else None
        )
        if raw_dict is None:
            raise ValueError("Each agent interval must be an object")

        agent_id = validate_agent_id(raw_dict.get("agent_id"))
        if agent_id is None:
            raise ValueError("Each agent interval must include a valid agent_id")

        start_s = _parse_nonneg_finite(raw_dict.get("start_s"), field_name="start_s")
        end_s = _parse_nonneg_finite(raw_dict.get("end_s"), field_name="end_s")

        raw_status = str(raw_dict.get("assignment_status") or "unverified")
        if raw_status not in {"verified", "unverified"}:
            raise ValueError(
                f"Interval assignment_status must be 'verified' or 'unverified', got {raw_status!r}"
            )
        raw_source = str(raw_dict.get("assignment_source") or "operator_manual")
        if raw_source not in ASSIGNMENT_SOURCES:
            raise ValueError(f"Unsupported interval assignment_source: {raw_source!r}")
        if raw_status == "verified" and raw_source not in VERIFIED_ASSIGNMENT_SOURCES:
            raise ValueError(
                f"Verified interval requires a verified assignment_source, got {raw_source!r}"
            )

        explicit_flag = raw_dict.get("boundaries_reliable")
        if explicit_flag is False:
            reliable = False
        else:
            reliable = bool(start_s is not None and end_s is not None and 0.0 <= start_s < end_s)

        normalized.append(
            {
                "agent_id": agent_id,
                "start_s": start_s,
                "end_s": end_s,
                "assignment_status": raw_status,
                "assignment_source": raw_source,
                "boundaries_reliable": reliable,
            }
        )
    return normalized


def intervals_have_reliable_boundaries(intervals: Sequence[dict[str, Any]]) -> bool:
    """Return True when every interval has valid bounds and distinct agents do not overlap."""
    if not intervals:
        return False
    parsed: list[tuple[float, float, str]] = []
    for iv in intervals:
        if not isinstance(iv, dict) or iv.get("boundaries_reliable") is not True:
            return False
        agent_id = iv.get("agent_id")
        start_s = iv.get("start_s")
        end_s = iv.get("end_s")
        if (
            not isinstance(agent_id, str)
            or not agent_id
            or isinstance(start_s, bool)
            or isinstance(end_s, bool)
            or not isinstance(start_s, int | float)
            or not isinstance(end_s, int | float)
        ):
            return False
        s_val = float(start_s)
        e_val = float(end_s)
        if not math.isfinite(s_val) or not math.isfinite(e_val) or s_val < 0.0 or e_val <= s_val:
            return False
        parsed.append((s_val, e_val, agent_id))

    parsed.sort(key=lambda entry: (entry[0], entry[1]))
    # Check pairwise overlap across distinct agents after start-time sorting.
    for idx, (_s1, e1, a1) in enumerate(parsed):
        for s2, _e2, a2 in parsed[idx + 1 :]:
            if s2 >= e1 - 1e-6:
                break
            if a1 != a2:
                return False
    return True


def collect_record_agent_ids(record: dict[str, Any] | None) -> set[str]:
    """Collect all canonical agent_id strings associated with a stored call record."""
    if not isinstance(record, dict):
        return set()
    ids: set[str] = set()
    top = record.get("agent_id")
    if isinstance(top, str) and top.strip():
        ids.add(top.strip())
    for iv in record.get("agent_intervals") or []:
        if isinstance(iv, dict):
            iv_agent = iv.get("agent_id")
            if isinstance(iv_agent, str) and iv_agent.strip():
                ids.add(iv_agent.strip())
    return ids


def evaluate_call_attribution(
    record: dict[str, Any], target_agent_id: str
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Determine whether a stored call is strictly attributable to ``target_agent_id``."""
    raw_intervals = record.get("agent_intervals")
    agent_intervals = (
        [iv for iv in raw_intervals if isinstance(iv, dict)]
        if isinstance(raw_intervals, list)
        else []
    )
    distinct_agents = {
        str(iv["agent_id"])
        for iv in agent_intervals
        if isinstance(iv.get("agent_id"), str) and str(iv["agent_id"]).strip()
    }
    rec_agent = record.get("agent_id")
    rec_agent_str = (
        str(rec_agent).strip() if isinstance(rec_agent, str) and rec_agent.strip() else None
    )

    if len(distinct_agents) > 1 or (
        len(distinct_agents) == 1 and rec_agent_str and rec_agent_str not in distinct_agents
    ):
        involved = set(distinct_agents)
        if rec_agent_str:
            involved.add(rec_agent_str)
        if (
            record.get("assignment_status") == "multi_agent_ambiguous"
            or len(distinct_agents) <= 1
            or not intervals_have_reliable_boundaries(agent_intervals)
        ):
            if (
                target_agent_id in involved
                or record.get("assignment_status") == "multi_agent_ambiguous"
            ):
                return False, "multi_agent_unreliable_boundaries", None
            return False, "other_agent", None

        matching = [iv for iv in agent_intervals if iv.get("agent_id") == target_agent_id]
        if not matching:
            return False, "other_agent", None
        if any(iv.get("assignment_status") != "verified" for iv in matching):
            return False, "unverified_assignment", None
        return True, None, {"intervals": matching, "multi_agent": True}

    rec_status = str(record.get("assignment_status") or "unknown")
    resolved_agent = rec_agent_str
    if resolved_agent is None and len(distinct_agents) == 1:
        resolved_agent = next(iter(distinct_agents))
        if rec_status == "unknown":
            rec_status = str(agent_intervals[0].get("assignment_status") or "unknown")

    if rec_status == "multi_agent_ambiguous":
        return False, "multi_agent_unreliable_boundaries", None
    if resolved_agent is None or rec_status == "unknown":
        return False, "unknown_agent", None
    if resolved_agent != target_agent_id:
        return False, "other_agent", None
    if rec_status != "verified":
        return False, "unverified_assignment", None
    return True, None, {"intervals": agent_intervals, "multi_agent": False}


__all__ = [
    "AGENT_ID_RE",
    "ASSIGNMENT_SOURCES",
    "ASSIGNMENT_STATUSES",
    "CALL_TYPE_RE",
    "DISALLOWED_AGENT_IDS",
    "SPEAKER_LABEL_RE",
    "VERIFIED_ASSIGNMENT_SOURCES",
    "collect_record_agent_ids",
    "evaluate_call_attribution",
    "intervals_have_reliable_boundaries",
    "normalize_call_type",
    "parse_aware_timestamp_utc",
    "validate_agent_id",
    "validate_agent_intervals",
]
