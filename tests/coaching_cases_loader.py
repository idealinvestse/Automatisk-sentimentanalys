"""Parametrized loader and turn converter for docs/NEON_COACHING_CASES.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CASES_PATH = Path(__file__).resolve().parent.parent / "docs" / "NEON_COACHING_CASES.json"

_CODE_TO_SPEAKER = {
    "A": "agent",
    "K": "customer",
    "U": "UNKNOWN",
}

LLM_STUB_IDS = frozenset({"K11", "K14", "K17"})
CACHE_IDS = frozenset({"K09"})
TIMESERIES_IDS = frozenset({"K10"})
ASSIGNMENT_IDS = frozenset({"K18"})


def load_coaching_cases(path: Path | None = None) -> dict[str, Any]:
    """Load synthetic Neon coaching specification cases from JSON."""
    target = path or CASES_PATH
    with target.open(encoding="utf-8") as handle:
        return dict(json.load(handle))


def all_cases(path: Path | None = None) -> list[dict[str, Any]]:
    data = load_coaching_cases(path)
    return list(data.get("cases", []))


def get_case_by_id(case_id: str, path: Path | None = None) -> dict[str, Any]:
    for case in all_cases(path):
        if case.get("id") == case_id:
            return case
    raise KeyError(f"Unknown coaching case id: {case_id}")


def case_group(case: dict[str, Any]) -> str:
    """Partition cases into dialogue, llm_stub, cache, timeseries, and assignments."""
    case_id = str(case.get("id", ""))
    if case_id in CACHE_IDS:
        return "cache"
    if case_id in TIMESERIES_IDS:
        return "timeseries"
    if case_id in ASSIGNMENT_IDS:
        return "assignments"
    if case_id in LLM_STUB_IDS:
        return "llm_stub"
    return "dialogue"


def grouped_cases(path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {
        "dialogue": [],
        "llm_stub": [],
        "cache": [],
        "timeseries": [],
        "assignments": [],
    }
    for case in all_cases(path):
        groups[case_group(case)].append(case)
    return groups


def turns_to_segments(case_input: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Convert specification turns/times/words into project segments and role_map."""
    turns = list(case_input.get("turns") or [])
    raw_times = case_input.get("times")
    has_times = isinstance(raw_times, list) and len(raw_times) == len(turns)

    segments: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, str) or len(turn) < 2 or turn[1] != " ":
            raise ValueError(f"Invalid turn encoding at index {idx}: expected '<A|K|U> <text>'")
        code = turn[0]
        if code not in _CODE_TO_SPEAKER:
            raise ValueError(f"Unsupported speaker code {code!r} at turn {idx}")
        speaker = _CODE_TO_SPEAKER[code]
        seg: dict[str, Any] = {
            "speaker": speaker,
            "text": turn[2:],
            "properties": {
                "turn_id": f"t{idx + 1}",
                "timing_known": has_times,
            },
        }
        if has_times and raw_times is not None:
            start, end = raw_times[idx]
            seg["start"] = float(start)
            seg["end"] = float(end)
        segments.append(seg)

    raw_words = case_input.get("words")
    if isinstance(raw_words, list) and segments:
        parsed_words = [
            {
                "word": str(word_entry[0]),
                "speaker": _CODE_TO_SPEAKER.get(str(word_entry[1]), "UNKNOWN"),
                "start": float(word_entry[2]),
                "end": float(word_entry[3]),
                "prob": 1.0,
            }
            for word_entry in raw_words
        ]
        if len(segments) == 1:
            segments[0]["words"] = parsed_words
        else:
            for pw in parsed_words:
                attached = False
                for seg in segments:
                    if (
                        "start" in seg
                        and "end" in seg
                        and seg["start"] <= pw["start"] <= seg["end"]
                    ):
                        seg.setdefault("words", []).append(pw)
                        attached = True
                        break
                if not attached:
                    segments[0].setdefault("words", []).append(pw)

    raw_ending = case_input.get("ending")
    if isinstance(raw_ending, str) and raw_ending.strip() and segments:
        segments[-1].setdefault("properties", {})["call_ending"] = raw_ending.strip()

    role_map = {"agent": "agent", "customer": "customer"}
    return segments, role_map
