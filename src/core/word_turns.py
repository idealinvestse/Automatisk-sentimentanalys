"""Pure word-level speaker attribution and non-destructive turn view (P5).

Assigns diarization speakers at word granularity and groups consecutive same-speaker
words into a separate ``word_turns`` view while keeping original ASR segments,
order, text, and segment counts untouched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .turns import speaker_role


def _finite_float(val: Any) -> float | None:
    """Parse finite float values while preserving ``None`` and rejecting NaN/inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _diar_segment_fields(ds: Any) -> tuple[float, float, str] | None:
    """Extract normalized ``(start, end, speaker)`` from a diarization segment or dict."""
    if isinstance(ds, dict):
        start = _finite_float(ds.get("start"))
        end = _finite_float(ds.get("end"))
        speaker = str(ds.get("speaker") or "").strip()
    else:
        start = _finite_float(getattr(ds, "start", None))
        end = _finite_float(getattr(ds, "end", None))
        speaker = str(getattr(ds, "speaker", None) or "").strip()
    if start is None or end is None or end < start:
        return None
    return start, end, speaker


@dataclass
class WordTurn:
    """Read-only turn view reconstructed from redacted words without mutating ASR segments."""

    turn_id: str
    speaker: str
    role: str
    start: float | None
    end: float | None
    text: str
    word_count: int
    word_start_index: int | None
    word_end_index: int | None
    segment_indices: list[int] = field(default_factory=list)
    word_refs: list[dict[str, int]] = field(default_factory=list)
    speaker_confidence: float = 0.0
    speaker_source: str | None = None
    speaker_reason: str | None = None
    overlap: bool = False
    overlap_speakers: list[str] = field(default_factory=list)
    timing_source: Literal["word_timestamps", "segment_fallback"] = "word_timestamps"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "turn_id": self.turn_id,
            "speaker": self.speaker,
            "role": self.role,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "word_count": self.word_count,
            "word_start_index": self.word_start_index,
            "word_end_index": self.word_end_index,
            "segment_indices": list(self.segment_indices),
            "word_refs": [dict(ref) for ref in self.word_refs],
            "speaker_confidence": self.speaker_confidence,
            "speaker_source": self.speaker_source,
            "speaker_reason": self.speaker_reason,
            "overlap": self.overlap,
            "timing_source": self.timing_source,
        }
        if self.overlap_speakers:
            out["overlap_speakers"] = list(self.overlap_speakers)
        return out


def assign_speakers_to_word_dicts(
    asr_segments: list[dict[str, Any]],
    diarization_segments: Sequence[Any],
    *,
    backend: str,
    speaker_assigned: bool,
    reason: str | None = None,
) -> list[dict[str, Any]]:
    """Annotate ``seg['words']`` dictionaries with word-level speaker provenance.

    Preserves word text, count, order, and timestamps without filtering short replies
    or shifting across punctuation.
    """
    parsed_diar: list[tuple[float, float, str]] = []
    for ds in diarization_segments or ():
        fields = _diar_segment_fields(ds)
        if fields is not None:
            parsed_diar.append(fields)

    no_acoustic = (not parsed_diar) or (not speaker_assigned) or (backend == "heuristic")
    for seg in asr_segments:
        if not isinstance(seg, dict):
            continue
        words = seg.get("words")
        if not isinstance(words, list) or not words:
            continue

        if no_acoustic:
            unassigned_src = (
                "vad_unassigned" if (not speaker_assigned or backend == "heuristic") else backend
            )
            unassigned_reason = reason or (
                "no_acoustic_diarization" if backend == "heuristic" else "empty_diarization"
            )
            for w in words:
                if not isinstance(w, dict):
                    continue
                w.pop("overlap_speakers", None)
                w["speaker"] = "UNKNOWN"
                w["speaker_confidence"] = 0.0
                w["speaker_source"] = unassigned_src
                w["speaker_reason"] = unassigned_reason
                w["overlap"] = False
            continue

        for w in words:
            if not isinstance(w, dict):
                continue
            w.pop("overlap_speakers", None)
            w_start = _finite_float(w.get("start"))
            w_end = _finite_float(w.get("end"))

            if w_start is None or w_end is None or w_end < w_start:
                w["speaker"] = "UNKNOWN"
                w["speaker_confidence"] = 0.0
                w["speaker_source"] = backend
                w["speaker_reason"] = "missing_word_timestamp"
                w["overlap"] = False
                continue

            if math.isclose(w_start, w_end, abs_tol=1e-9):
                assigned_speakers: set[str] = set()
                has_unknown = False
                for d_start, d_end, sp in parsed_diar:
                    if d_start <= w_start <= d_end:
                        if sp and sp.upper() != "UNKNOWN":
                            assigned_speakers.add(sp)
                        else:
                            has_unknown = True
                if len(assigned_speakers) > 1:
                    w["speaker"] = "UNKNOWN"
                    w["speaker_confidence"] = 0.0
                    w["speaker_source"] = backend
                    w["speaker_reason"] = "simultaneous_overlap"
                    w["overlap"] = True
                    w["overlap_speakers"] = sorted(assigned_speakers)
                elif len(assigned_speakers) == 1:
                    w["speaker"] = next(iter(assigned_speakers))
                    w["speaker_confidence"] = 1.0
                    w["speaker_source"] = backend
                    w["speaker_reason"] = "point_overlap"
                    w["overlap"] = False
                elif has_unknown:
                    w["speaker"] = "UNKNOWN"
                    w["speaker_confidence"] = 0.0
                    w["speaker_source"] = "vad_unassigned"
                    w["speaker_reason"] = reason or "no_acoustic_diarization"
                    w["overlap"] = False
                else:
                    w["speaker"] = "UNKNOWN"
                    w["speaker_confidence"] = 0.0
                    w["speaker_source"] = backend
                    w["speaker_reason"] = "no_diarization_overlap"
                    w["overlap"] = False
                continue

            speaker_votes: dict[str, float] = {}
            intervals: list[tuple[float, float, str]] = []
            unknown_overlap = 0.0
            for d_start, d_end, sp in parsed_diar:
                lo = max(w_start, d_start)
                hi = min(w_end, d_end)
                overlap_dur = hi - lo
                if overlap_dur > 1e-9:
                    if sp and sp.upper() != "UNKNOWN":
                        intervals.append((lo, hi, sp))
                        speaker_votes[sp] = speaker_votes.get(sp, 0.0) + overlap_dur
                    else:
                        unknown_overlap += overlap_dur

            active_until: dict[str, float] = {}
            simultaneous: set[str] = set()
            for lo, hi, sp in sorted(intervals):
                for other, until in active_until.items():
                    if other != sp and until > lo + 1e-9:
                        simultaneous.update((other, sp))
                active_until[sp] = max(active_until.get(sp, hi), hi)
            active_speakers = sorted(simultaneous)

            if len(active_speakers) > 1:
                w["speaker"] = "UNKNOWN"
                w["speaker_confidence"] = 0.0
                w["speaker_source"] = backend
                w["speaker_reason"] = "simultaneous_overlap"
                w["overlap"] = True
                w["overlap_speakers"] = active_speakers
            elif not speaker_votes:
                w["speaker"] = "UNKNOWN"
                w["speaker_confidence"] = 0.0
                w["speaker_source"] = "vad_unassigned" if unknown_overlap > 0 else backend
                w["speaker_reason"] = (
                    (reason or "no_acoustic_diarization")
                    if unknown_overlap > 0
                    else "no_diarization_overlap"
                )
                w["overlap"] = False
            else:
                dominant = max(speaker_votes.items(), key=lambda kv: kv[1])
                if (
                    sum(math.isclose(v, dominant[1], abs_tol=1e-9) for v in speaker_votes.values())
                    > 1
                ):
                    w["speaker"] = "UNKNOWN"
                    w["speaker_confidence"] = 0.0
                    w["speaker_source"] = backend
                    w["speaker_reason"] = "equal_overlap"
                    w["overlap"] = False
                else:
                    total = sum(speaker_votes.values()) + unknown_overlap
                    w["speaker"] = dominant[0]
                    w["speaker_confidence"] = round(dominant[1] / total, 3) if total > 0 else 0.0
                    w["speaker_source"] = backend
                    w["speaker_reason"] = "dominant_overlap"
                    w["overlap"] = False

    return asr_segments


def _attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def build_word_turns(
    segments: Sequence[Any],
    role_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a non-destructive ``word_turns_v1`` turn view from redacted segments."""
    turns: list[WordTurn] = []
    open_words: list[dict[str, Any]] = []
    open_key: tuple[str, bool, tuple[str, ...]] | None = None

    global_word_idx = 0
    total_word_count = 0
    assigned_word_count = 0
    unknown_word_count = 0
    overlap_word_count = 0
    missing_timestamp_word_count = 0

    def _flush_open() -> None:
        nonlocal open_words, open_key
        if not open_words:
            open_key = None
            return
        first = open_words[0]
        sp = str(first["speaker"])
        role = speaker_role(sp, role_map)
        starts = [x["start"] for x in open_words if x["start"] is not None]
        ends = [x["end"] for x in open_words if x["end"] is not None]
        confs = [x["confidence"] for x in open_words if x["confidence"] is not None]
        is_unknown = sp.strip().upper() == "UNKNOWN"
        if is_unknown:
            mean_conf = 0.0
        elif confs:
            mean_conf = round(sum(confs) / len(confs), 3)
        else:
            mean_conf = 1.0

        turns.append(
            WordTurn(
                turn_id=f"turn_{len(turns):04d}",
                speaker=sp,
                role=role,
                start=min(starts) if starts else None,
                end=max(ends) if ends else None,
                text=" ".join(x["token"] for x in open_words),
                word_count=len(open_words),
                word_start_index=open_words[0]["global_idx"],
                word_end_index=open_words[-1]["global_idx"],
                segment_indices=sorted({int(x["seg_idx"]) for x in open_words}),
                word_refs=[
                    {
                        "segment_index": int(x["seg_idx"]),
                        "word_index": int(x["word_idx"]),
                        "global_word_index": int(x["global_idx"]),
                    }
                    for x in open_words
                ],
                speaker_confidence=mean_conf,
                speaker_source=first["source"],
                speaker_reason=first["reason"],
                overlap=bool(first["overlap"]),
                overlap_speakers=list(first["overlap_speakers"]),
                timing_source="word_timestamps",
            )
        )
        open_words = []
        open_key = None

    for seg_idx, seg in enumerate(segments or ()):
        raw_words = _attr_or_key(seg, "words") or []
        seg_text = str(_attr_or_key(seg, "text") or "").strip()
        raw_seg_speaker = str(_attr_or_key(seg, "speaker") or "").strip()
        seg_speaker = raw_seg_speaker or "UNKNOWN"
        seg_conf = _finite_float(_attr_or_key(seg, "speaker_confidence"))
        seg_source = _attr_or_key(seg, "speaker_source")
        seg_reason = _attr_or_key(seg, "speaker_reason")
        seg_overlap = bool(_attr_or_key(seg, "overlap", False))
        seg_overlap_speakers = [
            str(sp) for sp in (_attr_or_key(seg, "overlap_speakers") or []) if sp
        ]

        has_nonempty_words = bool(
            raw_words and any(str(_attr_or_key(w, "word") or "").strip() for w in raw_words)
        )
        if has_nonempty_words:
            for word_idx, w in enumerate(raw_words):
                tok = str(_attr_or_key(w, "word") or "").strip()
                if not tok:
                    continue
                g_idx = global_word_idx
                global_word_idx += 1
                total_word_count += 1

                raw_w_speaker = str(_attr_or_key(w, "speaker") or "").strip()
                w_speaker = raw_w_speaker or seg_speaker
                w_start = _finite_float(_attr_or_key(w, "start"))
                w_end = _finite_float(_attr_or_key(w, "end"))
                raw_w_conf = _finite_float(_attr_or_key(w, "speaker_confidence"))
                w_source = _attr_or_key(w, "speaker_source") or seg_source
                w_reason = _attr_or_key(w, "speaker_reason") or seg_reason
                raw_w_overlap = _attr_or_key(w, "overlap")
                w_overlap = bool(raw_w_overlap) if raw_w_overlap is not None else seg_overlap
                raw_w_ov_sp = _attr_or_key(w, "overlap_speakers")
                w_ov_speakers = (
                    sorted({str(sp) for sp in raw_w_ov_sp if sp})
                    if raw_w_ov_sp
                    else (sorted(set(seg_overlap_speakers)) if w_overlap else [])
                )

                is_unknown = w_speaker.strip().upper() == "UNKNOWN"
                if is_unknown:
                    unknown_word_count += 1
                    w_conf: float | None = 0.0
                else:
                    assigned_word_count += 1
                    w_conf = raw_w_conf if raw_w_conf is not None else seg_conf

                if w_overlap:
                    overlap_word_count += 1
                if w_start is None or w_end is None or w_reason == "missing_word_timestamp":
                    missing_timestamp_word_count += 1

                group_key = (w_speaker, w_overlap, tuple(w_ov_speakers))
                if open_key is not None and open_key != group_key:
                    _flush_open()
                open_key = group_key
                open_words.append(
                    {
                        "token": tok,
                        "start": w_start,
                        "end": w_end,
                        "seg_idx": seg_idx,
                        "word_idx": word_idx,
                        "global_idx": g_idx,
                        "speaker": w_speaker,
                        "confidence": w_conf,
                        "source": w_source,
                        "reason": w_reason,
                        "overlap": w_overlap,
                        "overlap_speakers": w_ov_speakers,
                    }
                )
        elif seg_text:
            _flush_open()
            text_tokens = [tok for tok in seg_text.split() if tok.strip()]
            n_tokens = len(text_tokens)
            total_word_count += n_tokens
            is_unknown = seg_speaker.strip().upper() == "UNKNOWN"
            if is_unknown:
                unknown_word_count += n_tokens
                conf = 0.0
            else:
                assigned_word_count += n_tokens
                conf = seg_conf if seg_conf is not None else 1.0
            if seg_overlap:
                overlap_word_count += n_tokens
            s_start = _finite_float(_attr_or_key(seg, "start"))
            s_end = _finite_float(_attr_or_key(seg, "end"))
            if s_start is None or s_end is None:
                missing_timestamp_word_count += n_tokens
            turns.append(
                WordTurn(
                    turn_id=f"turn_{len(turns):04d}",
                    speaker=seg_speaker,
                    role=speaker_role(seg_speaker, role_map),
                    start=s_start,
                    end=s_end,
                    text=seg_text,
                    word_count=n_tokens,
                    word_start_index=None,
                    word_end_index=None,
                    segment_indices=[seg_idx],
                    word_refs=[],
                    speaker_confidence=conf,
                    speaker_source=seg_source,
                    speaker_reason=seg_reason,
                    overlap=seg_overlap,
                    overlap_speakers=sorted(set(seg_overlap_speakers)) if seg_overlap else [],
                    timing_source="segment_fallback",
                )
            )

    _flush_open()

    return {
        "schema": "word_turns_v1",
        "source_segment_count": len(segments or ()),
        "turn_count": len(turns),
        "word_count": total_word_count,
        "assigned_word_count": assigned_word_count,
        "unknown_word_count": unknown_word_count,
        "assigned_word_ratio": round(assigned_word_count / total_word_count, 3)
        if total_word_count
        else 0.0,
        "unknown_word_ratio": round(unknown_word_count / total_word_count, 3)
        if total_word_count
        else 0.0,
        "overlap_word_count": overlap_word_count,
        "missing_timestamp_word_count": missing_timestamp_word_count,
        "turns": [t.to_dict() for t in turns],
    }


__all__ = [
    "WordTurn",
    "assign_speakers_to_word_dicts",
    "build_word_turns",
]
