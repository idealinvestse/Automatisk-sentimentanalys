"""Fixed-role and call-level speaker diarization evaluation engine (P1).

Implements the decision rules in ``docs/DIARIZATION_PLAN.md``:
- Separates fixed-role turn evaluation (``agent`` / ``customer`` / ``other``)
  from permutation-invariant ``cpWER`` / ``tcpWER`` so swapped agent/customer
  labels can never hide behind permutation scoring.
- Time-constrained sequential word alignment that never peeks at predicted roles.
- Critical-word escalation (wrong role on a critical word fails the turn).
- Preserves failed/empty/abstained calls in the coverage denominator.
- Paired call-level 95% bootstrap confidence intervals and strict acceptance gates.
- Privacy-safe JSON reports (zero raw transcript text or quotes persisted).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..core.turns import speaker_role

TurnOutcome = Literal["correct", "wrong", "unanswered"]

FROZEN_LOCAL_BASELINE: dict[str, Any] = {
    "name": "frozen_local_kb_whisper",
    "asr_provider": "local",
    "asr_backend": "faster",
    "asr_model": "kb-whisper-large",
    "diarization_backend": "heuristic",
}

ABSTAIN_REFERENCE_BASELINE: dict[str, Any] = {
    "name": "abstain_unknown_reference",
    "asr_provider": "local",
    "asr_backend": "faster",
    "asr_model": "kb-whisper-large",
    "diarization_backend": "abstain",
}


class ReferenceTurn(BaseModel):
    """Manually annotated meaningful call turn used as evaluation ground truth."""

    turn_id: str
    speaker: str | None = None
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    role: Literal["agent", "customer", "other"]
    text: str
    overlap: bool = False
    handover: bool = False
    critical_words: list[str] = Field(default_factory=list)
    ambiguous: bool = False


class HypothesisWord(BaseModel):
    """Predicted word token with assigned role and optional timestamps."""

    word: str
    role: str = "unknown"
    start: float | None = None
    end: float | None = None
    speaker: str | None = None


class QaExpectation(BaseModel):
    """Expected QA decision outcome for QA decision audit."""

    expected_status: Literal["passed", "failed", "not_evaluable"] | None = None
    expected_speaker_role: str | None = None
    expected_evidence_substrings: list[str] = Field(default_factory=list)


class ReferenceCall(BaseModel):
    """Annotated call record for diarization and role-attribution benchmarking."""

    call_id: str
    recording_type: str = "mono"
    split: Literal["dev", "test"] = "dev"
    audio_path: str | None = None
    audio_duration_s: float | None = None
    turns: list[ReferenceTurn] = Field(default_factory=list)
    qa_expectation: QaExpectation | None = None
    # AUD-04: provenance for acceptance decisions. Machine-generated drafts
    # (audio diarize-init-ref) stay "draft" and can never production-approve.
    annotation_status: Literal["draft", "human_verified"] = "draft"
    locked: bool = False


class CallHypothesis(BaseModel):
    """Model hypothesis produced for a single ReferenceCall."""

    call_id: str
    ok: bool = True
    error: str | None = None
    words: list[HypothesisWord] = Field(default_factory=list)
    qa_result: dict[str, Any] | None = None
    der: float | None = None
    latency_s: float | None = None
    audio_duration_s: float | None = None
    peak_memory_mb: float | None = None
    peak_gpu_memory_mb: float | None = None


class SubgroupCounts(BaseModel):
    """Turn-level outcome counts for a subgroup."""

    evaluable_turns: int = 0
    correct: int = 0
    wrong: int = 0
    unanswered: int = 0

    @property
    def correct_per_100(self) -> float:
        return (self.correct / self.evaluable_turns) * 100.0 if self.evaluable_turns else 0.0

    @property
    def wrong_per_100(self) -> float:
        return (self.wrong / self.evaluable_turns) * 100.0 if self.evaluable_turns else 0.0


class CallDiarizationEvalResult(BaseModel):
    """Per-call evaluation metrics without raw transcript text."""

    call_id: str
    recording_type: str = "mono"
    split: str = "dev"
    ok: bool = True
    error: str | None = None
    evaluable_turns: int = 0
    ambiguous_turns: int = 0
    turn_correct: int = 0
    turn_wrong: int = 0
    turn_unanswered: int = 0
    critical_wrong: int = 0
    critical_unanswered: int = 0
    word_correct: int = 0
    word_wrong: int = 0
    word_unanswered: int = 0
    wer: float | None = None
    cpwer: float | None = None
    tcpwer: float | None = None
    der: float | None = None
    by_role: dict[str, SubgroupCounts] = Field(default_factory=dict)
    overlap_counts: SubgroupCounts = Field(default_factory=SubgroupCounts)
    handover_counts: SubgroupCounts = Field(default_factory=SubgroupCounts)
    qa_right_speaker_and_evidence: int = 0
    qa_false_deductions: int = 0
    qa_not_evaluable: int = 0
    qa_free_passes: int = 0
    qa_total_checked: int = 0
    latency_s: float | None = None
    audio_duration_s: float | None = None
    rtf: float | None = None
    peak_memory_mb: float | None = None
    peak_gpu_memory_mb: float | None = None


class DiarizationEvalSummary(BaseModel):
    """Aggregated evaluation summary across calls."""

    total_calls: int = 0
    ok_calls: int = 0
    failed_calls: int = 0
    evaluable_turns: int = 0
    ambiguous_turns: int = 0
    turn_correct: int = 0
    turn_wrong: int = 0
    turn_unanswered: int = 0
    correct_per_100: float = 0.0
    wrong_per_100: float = 0.0
    unanswered_per_100: float = 0.0
    error_rate_among_answered: float | None = None
    coverage: float = 0.0
    word_correct: int = 0
    word_wrong: int = 0
    word_unanswered: int = 0
    wder_fixed_role: float | None = None
    mean_wer: float | None = None
    mean_cpwer: float | None = None
    mean_tcpwer: float | None = None
    mean_der: float | None = None
    critical_wrong: int = 0
    critical_unanswered: int = 0
    by_role: dict[str, SubgroupCounts] = Field(default_factory=dict)
    by_recording_type: dict[str, SubgroupCounts] = Field(default_factory=dict)
    overlap_stats: SubgroupCounts = Field(default_factory=SubgroupCounts)
    handover_stats: SubgroupCounts = Field(default_factory=SubgroupCounts)
    qa_audit: dict[str, int] = Field(default_factory=dict)
    p95_latency_s: float | None = None
    mean_rtf: float | None = None
    max_peak_memory_mb: float | None = None
    max_peak_gpu_memory_mb: float | None = None


class DiarizationEvalRun(BaseModel):
    """Complete run record for one candidate or baseline configuration."""

    run_id: str
    preset: str = "custom"
    timestamp: str
    cold_start: bool = False
    calls: list[CallDiarizationEvalResult] = Field(default_factory=list)
    summary: DiarizationEvalSummary = Field(default_factory=DiarizationEvalSummary)


class DiarizationComparisonReport(BaseModel):
    """Reproducible baseline vs. candidate comparison report (no raw transcript text)."""

    timestamp: str
    baseline_name: str
    candidate_name: str
    speed_only: bool = False
    paired_calls: int = 0
    baseline_summary: DiarizationEvalSummary
    candidate_summary: DiarizationEvalSummary
    relative_error_reduction: float | None = None
    error_reduction_ci_95: tuple[float, float] | None = None
    correct_per_100_delta: float = 0.0
    coverage_delta: float = 0.0
    wer_delta: float | None = None
    p95_latency_ratio: float | None = None
    new_critical_wrong: int = 0
    degraded_subgroups: list[str] = Field(default_factory=list)
    accepted: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)


_WORD_STRIP_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


def _normalize_word(token: str) -> str:
    """Normalize a token for alignment/WER while preserving Swedish letters and digits."""
    cleaned = _WORD_STRIP_RE.sub("", (token or "").strip().casefold())
    return cleaned


def _tokenize_words(text: str) -> list[str]:
    """Split text into normalized non-empty word tokens."""
    out: list[str] = []
    for raw in (text or "").split():
        norm = _normalize_word(raw)
        if norm:
            out.append(norm)
    return out


def _normalize_role(role: str | None) -> str:
    """Normalize a predicted role label into ``agent | customer | other | unknown``."""
    if not isinstance(role, str) or not role.strip():
        return "unknown"
    low = role.strip().casefold()
    if low == "other":
        return "other"
    mapped = speaker_role(low)
    if mapped != "unknown":
        return mapped
    return "unknown"


def _build_ref_tokens(
    turns: Sequence[ReferenceTurn],
) -> tuple[list[dict[str, Any]], int]:
    """Flatten evaluable reference turns into sequential word tokens with time bounds."""
    tokens: list[dict[str, Any]] = []
    ambiguous_count = 0
    for turn_idx, turn in enumerate(turns):
        if turn.ambiguous:
            ambiguous_count += 1
            continue
        words = _tokenize_words(turn.text)
        n = len(words)
        dur = max(0.0, turn.end - turn.start)
        critical_indices: set[int] = set()
        for cw in turn.critical_words:
            cw_tokens = _tokenize_words(cw)
            if not cw_tokens:
                continue
            if len(cw_tokens) == 1:
                for pos, w in enumerate(words):
                    if w == cw_tokens[0]:
                        critical_indices.add(pos)
            else:
                span_len = len(cw_tokens)
                for pos in range(0, max(0, n - span_len + 1)):
                    if words[pos : pos + span_len] == cw_tokens:
                        critical_indices.update(range(pos, pos + span_len))

        for w_idx, w in enumerate(words):
            w_start = turn.start + (dur * w_idx / max(1, n))
            w_end = turn.start + (dur * (w_idx + 1) / max(1, n))
            tokens.append(
                {
                    "word": w,
                    "turn_idx": turn_idx,
                    "turn_id": turn.turn_id,
                    "speaker": turn.speaker or turn.role,
                    "turn_start": turn.start,
                    "turn_end": turn.end,
                    "word_start": w_start,
                    "word_end": w_end,
                    "role": turn.role,
                    "is_critical": w_idx in critical_indices,
                }
            )
    return tokens, ambiguous_count


def _build_hyp_tokens(words: Sequence[HypothesisWord]) -> list[dict[str, Any]]:
    """Normalize hypothesis words without exposing role to alignment."""
    tokens: list[dict[str, Any]] = []
    for item in words:
        norm = _normalize_word(item.word)
        if not norm:
            continue
        tokens.append(
            {
                "word": norm,
                "role": _normalize_role(item.role),
                "start": item.start,
                "end": item.end,
                "speaker": item.speaker or item.role or "unknown",
            }
        )
    return tokens


def _time_compatible(ref_tok: dict[str, Any], hyp_tok: dict[str, Any], collar_s: float) -> bool:
    """True when hypothesis word timing overlaps the reference turn window +/- collar."""
    h_start = hyp_tok.get("start")
    h_end = hyp_tok.get("end")
    if h_start is None and h_end is None:
        return True
    start = float(h_start if h_start is not None else h_end)  # type: ignore[arg-type]
    end = float(h_end if h_end is not None else h_start)  # type: ignore[arg-type]
    if end < start:
        start, end = end, start
    win_start = float(ref_tok["turn_start"]) - collar_s
    win_end = float(ref_tok["turn_end"]) + collar_s
    return end >= win_start and start <= win_end


def align_words_time_constrained(
    ref_tokens: Sequence[dict[str, Any]],
    hyp_tokens: Sequence[dict[str, Any]],
    *,
    collar_s: float = 1.0,
) -> tuple[list[int | None], int, int, int]:
    """Align *ref_tokens* and *hyp_tokens* sequentially without reading predicted roles.

    Returns:
        ``(ref_to_hyp_index, substitutions, deletions, insertions)``
    """
    n = len(ref_tokens)
    m = len(hyp_tokens)
    if n == 0:
        return [], 0, 0, m
    if m == 0:
        return [None] * n, 0, n, 0

    inf = 10**9
    # Flat DP tables for compact O(n * m) edit distance (sub/del/ins = 1).
    dp = [inf] * ((n + 1) * (m + 1))
    # op codes: 0=match, 1=sub, 2=del, 3=ins
    back = [0] * ((n + 1) * (m + 1))
    stride = m + 1

    for i in range(n + 1):
        dp[i * stride] = i
        back[i * stride] = 2
    for j in range(m + 1):
        dp[j] = j
        back[j] = 3
    back[0] = 0

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        r_word = r_tok["word"]
        row_off = i * stride
        prev_row_off = (i - 1) * stride
        for j in range(1, m + 1):
            h_tok = hyp_tokens[j - 1]
            del_cost = dp[prev_row_off + j] + 1
            ins_cost = dp[row_off + (j - 1)] + 1

            best_cost = del_cost
            best_op = 2
            if ins_cost < best_cost:
                best_cost = ins_cost
                best_op = 3

            if _time_compatible(r_tok, h_tok, collar_s):
                is_match = r_word == h_tok["word"]
                diag_cost = dp[prev_row_off + (j - 1)] + (0 if is_match else 1)
                if diag_cost <= best_cost:
                    best_cost = diag_cost
                    best_op = 0 if is_match else 1

            dp[row_off + j] = best_cost
            back[row_off + j] = best_op

    # Backtrack alignment
    ref_to_hyp: list[int | None] = [None] * n
    subs = 0
    dels = 0
    ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i * stride + j]
        if i > 0 and j > 0 and op in (0, 1):
            ref_to_hyp[i - 1] = j - 1
            if op == 1:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 2):
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return ref_to_hyp, subs, dels, ins


def _levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> tuple[int, int, int, int]:
    """Compute ``(edits, subs, dels, ins)`` between two word sequences."""
    n, m = len(a), len(b)
    if n == 0:
        return m, 0, 0, m
    if m == 0:
        return n, 0, n, 0

    stride = m + 1
    dp = [0] * ((n + 1) * stride)
    back = [0] * ((n + 1) * stride)
    for i in range(n + 1):
        dp[i * stride] = i
        back[i * stride] = 2
    for j in range(m + 1):
        dp[j] = j
        back[j] = 3
    back[0] = 0

    for i in range(1, n + 1):
        row = i * stride
        prev = (i - 1) * stride
        ai = a[i - 1]
        for j in range(1, m + 1):
            d_cost = dp[prev + j] + 1
            i_cost = dp[row + j - 1] + 1
            s_cost = dp[prev + j - 1] + (0 if ai == b[j - 1] else 1)
            if s_cost <= d_cost and s_cost <= i_cost:
                dp[row + j] = s_cost
                back[row + j] = 0 if ai == b[j - 1] else 1
            elif d_cost <= i_cost:
                dp[row + j] = d_cost
                back[row + j] = 2
            else:
                dp[row + j] = i_cost
                back[row + j] = 3

    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i * stride + j]
        if i > 0 and j > 0 and op in (0, 1):
            if op == 1:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 2):
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return dp[n * stride + m], subs, dels, ins


def _compute_cpwer_and_tcpwer(
    ref_tokens: Sequence[dict[str, Any]],
    hyp_tokens: Sequence[dict[str, Any]],
    *,
    collar_s: float = 1.0,
) -> tuple[float | None, float | None]:
    """Compute cpWER and time-constrained tcpWER across speaker streams.

    Uses ``meeteval`` when installed and timestamp-compatible, falling back to an
    exact pure-Python minimum-permutation solver over speaker-concatenated streams.
    """
    if not ref_tokens:
        return None, None

    # Group reference tokens by reference role/speaker
    ref_streams: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tok in ref_tokens:
        ref_streams[str(tok["speaker"])].append(tok)

    hyp_streams: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tok in hyp_tokens:
        sp = str(tok.get("speaker") or tok.get("role") or "unknown")
        hyp_streams[sp].append(tok)

    ref_keys = list(ref_streams.keys())
    hyp_keys = list(hyp_streams.keys())
    total_ref_words = len(ref_tokens)

    # Attempt MeetEval first for cpWER if available
    meeteval_cpwer: float | None = None
    try:
        from meeteval.wer import cpwer as _meeteval_cpwer  # type: ignore

        ref_seg_map = {k: " ".join(t["word"] for t in v) for k, v in ref_streams.items()}
        hyp_seg_map = {k: " ".join(t["word"] for t in v) for k, v in hyp_streams.items()}
        res = _meeteval_cpwer(
            [{"speaker": k, "words": txt} for k, txt in ref_seg_map.items()],
            [{"speaker": k, "words": txt} for k, txt in hyp_seg_map.items()],
        )
        meeteval_cpwer = float(res.error_rate)
    except Exception:
        meeteval_cpwer = None

    def _min_perm_wer(time_constrained: bool) -> float:
        # Pad speakers so every reference stream can pair with a distinct hyp stream or empty.
        width = max(len(ref_keys), len(hyp_keys))
        padded_ref: list[str | None] = list(ref_keys) + [None] * (width - len(ref_keys))
        padded_hyp: list[str | None] = list(hyp_keys) + [None] * (width - len(hyp_keys))

        def _pair_edits(rk: str | None, hk: str | None) -> int:
            r_list = ref_streams.get(rk, []) if rk is not None else []
            h_list = hyp_streams.get(hk, []) if hk is not None else []
            if not time_constrained:
                edits, _, _, _ = _levenshtein_distance(
                    [t["word"] for t in r_list],
                    [t["word"] for t in h_list],
                )
                return edits
            _, subs, dels, ins = align_words_time_constrained(r_list, h_list, collar_s=collar_s)
            return subs + dels + ins

        if width <= 6:
            best_edits: int | None = None
            pair_cache: dict[tuple[str | None, str | None], int] = {}
            for perm in itertools.permutations(padded_hyp):
                total = 0
                for rk, hk in zip(padded_ref, perm, strict=True):
                    key = (rk, hk)
                    if key not in pair_cache:
                        pair_cache[key] = _pair_edits(rk, hk)
                    total += pair_cache[key]
                if best_edits is None or total < best_edits:
                    best_edits = total
            return round((best_edits or 0) / max(1, total_ref_words), 4)

        # Greedy minimum-cost pairing for unusually large speaker counts (>6).
        used: set[int] = set()
        total_edits = 0
        for rk in padded_ref:
            best_j = -1
            best_cost: int | None = None
            for j, hk in enumerate(padded_hyp):
                if j in used:
                    continue
                c = _pair_edits(rk, hk)
                if best_cost is None or c < best_cost:
                    best_cost = c
                    best_j = j
            if best_j >= 0:
                used.add(best_j)
                total_edits += best_cost or 0
        return round(total_edits / max(1, total_ref_words), 4)

    cpwer = meeteval_cpwer if meeteval_cpwer is not None else _min_perm_wer(False)
    tcpwer = _min_perm_wer(True)
    return round(cpwer, 4), round(tcpwer, 4)


def diarization_error_rate(
    turns: Sequence[ReferenceTurn], intervals: Sequence[dict[str, Any]]
) -> float | None:
    """Zero-collar DER over timed speech, including overlaps and false alarms.

    Requires reference speaker IDs. Roles alone cannot separate two agents.
    """
    if not turns or any(t.ambiguous or not t.speaker or t.end <= t.start for t in turns):
        return None
    from scipy.optimize import linear_sum_assignment

    events: dict[float, list[tuple[int, str, int]]] = defaultdict(list)
    for channel, rows in enumerate(
        (
            [(t.start, t.end, str(t.speaker)) for t in turns],
            [
                (float(s["start"]), float(s["end"]), str(s["speaker"]))
                for s in intervals
                if s.get("speaker") and str(s["speaker"]).upper() != "UNKNOWN"
            ],
        )
    ):
        for start, end, speaker in rows:
            if end > start:
                events[start].append((channel, speaker, 1))
                events[end].append((channel, speaker, -1))
    active: list[Counter[str]] = [Counter(), Counter()]
    overlap: dict[tuple[str, str], float] = defaultdict(float)
    duration = errors = previous = 0.0
    for time in sorted(events):
        dt = time - previous
        ref, hyp = active
        duration += dt * len(ref)
        errors += dt * max(len(ref), len(hyp))
        for a in ref:
            for b in hyp:
                overlap[a, b] += dt
        for channel, speaker, delta in events[time]:
            active[channel][speaker] += delta
            if not active[channel][speaker]:
                del active[channel][speaker]
        previous = time
    if overlap:
        refs = sorted({a for a, _ in overlap})
        hyps = sorted({b for _, b in overlap})
        matrix = [[overlap[a, b] for b in hyps] for a in refs]
        rows_idx, cols_idx = linear_sum_assignment(matrix, maximize=True)
        errors -= sum(matrix[i][j] for i, j in zip(rows_idx, cols_idx, strict=True))
    return round(max(0.0, errors) / duration, 4) if duration else None


def _audit_qa_outcome(
    expectation: QaExpectation | None,
    qa_result: dict[str, Any] | None,
) -> dict[str, int]:
    """Compare QA decision and evidence against expectation."""
    counts = {
        "checked": 0,
        "right_speaker_and_evidence": 0,
        "false_deductions": 0,
        "not_evaluable": 0,
        "free_passes": 0,
    }
    if expectation is None or qa_result is None:
        return counts

    counts["checked"] = 1
    actual_status = qa_result.get("status")
    if actual_status not in {"passed", "failed", "not_evaluable"}:
        passed_val = qa_result.get("passed")
        if passed_val is True:
            actual_status = "passed"
        elif passed_val is False:
            actual_status = "failed"
        else:
            actual_status = "not_evaluable"

    if actual_status == "not_evaluable":
        counts["not_evaluable"] = 1

    exp_status = expectation.expected_status
    if exp_status == "failed" and actual_status == "passed":
        counts["free_passes"] = 1
    elif exp_status == "passed" and actual_status == "failed":
        counts["false_deductions"] = 1

    # Check speaker + evidence match when expected. AUD-02: the expected role
    # and every expected substring must co-occur in ONE evidence span. The
    # previous check pooled roles and texts across all spans, so an agent
    # span saying "Hej" plus a customer span saying the expected word counted
    # as "right speaker said the right thing". Plain ``evidence`` strings
    # carry no speaker attribution and can never satisfy this check.
    status_ok = exp_status is None or actual_status == exp_status
    spans: list[tuple[str, str]] = []  # (text_casefold, role_casefold)
    for crit in qa_result.get("criteria_results") or []:
        if not isinstance(crit, dict):
            continue
        for sp in crit.get("evidence_spans") or []:
            if isinstance(sp, dict) and sp.get("text"):
                spans.append(
                    (
                        str(sp["text"]).casefold(),
                        str(sp.get("speaker_role") or "").casefold(),
                    )
                )

    expected_role = (
        expectation.expected_speaker_role.casefold() if expectation.expected_speaker_role else None
    )
    expected_subs = [s.casefold() for s in expectation.expected_evidence_substrings]
    if expected_role is None and not expected_subs:
        evidence_ok = True
    else:
        evidence_ok = any(
            (expected_role is None or role == expected_role)
            and all(sub in text for sub in expected_subs)
            for text, role in spans
        )
    if status_ok and evidence_ok:
        counts["right_speaker_and_evidence"] = 1

    return counts


def evaluate_call_fixed_roles(
    call: ReferenceCall,
    hypothesis: CallHypothesis,
    *,
    collar_s: float = 1.0,
) -> CallDiarizationEvalResult:
    """Evaluate one call using fixed-role turn rules and WER/cpWER/tcpWER."""
    ref_tokens, ambiguous_turns = _build_ref_tokens(call.turns)
    evaluable_turn_objs = [t for t in call.turns if not t.ambiguous]
    evaluable_turns = len(evaluable_turn_objs)

    duration = hypothesis.audio_duration_s or call.audio_duration_s
    rtf = (
        round(hypothesis.latency_s / duration, 4)
        if hypothesis.latency_s is not None and duration and duration > 0
        else None
    )

    by_role: dict[str, SubgroupCounts] = {}
    overlap_counts = SubgroupCounts()
    handover_counts = SubgroupCounts()

    def _record_subgroup(turn: ReferenceTurn, outcome: TurnOutcome) -> None:
        rc = by_role.setdefault(turn.role, SubgroupCounts())
        rc.evaluable_turns += 1
        setattr(rc, outcome, getattr(rc, outcome) + 1)
        if turn.overlap:
            overlap_counts.evaluable_turns += 1
            setattr(overlap_counts, outcome, getattr(overlap_counts, outcome) + 1)
        if turn.handover:
            handover_counts.evaluable_turns += 1
            setattr(handover_counts, outcome, getattr(handover_counts, outcome) + 1)

    qa_counts = _audit_qa_outcome(call.qa_expectation, hypothesis.qa_result)

    # Failed or aborted job: all evaluable turns remain in denominator as unanswered.
    if not hypothesis.ok:
        for turn in evaluable_turn_objs:
            _record_subgroup(turn, "unanswered")
        return CallDiarizationEvalResult(
            call_id=call.call_id,
            recording_type=call.recording_type,
            split=call.split,
            ok=False,
            error=hypothesis.error or "job_failed",
            evaluable_turns=evaluable_turns,
            ambiguous_turns=ambiguous_turns,
            turn_correct=0,
            turn_wrong=0,
            turn_unanswered=evaluable_turns,
            word_unanswered=len(ref_tokens),
            wer=1.0 if ref_tokens else None,
            cpwer=1.0 if ref_tokens else None,
            tcpwer=1.0 if ref_tokens else None,
            der=hypothesis.der,
            by_role=by_role,
            overlap_counts=overlap_counts,
            handover_counts=handover_counts,
            qa_right_speaker_and_evidence=qa_counts["right_speaker_and_evidence"],
            qa_false_deductions=qa_counts["false_deductions"],
            qa_not_evaluable=qa_counts["not_evaluable"],
            qa_free_passes=qa_counts["free_passes"],
            qa_total_checked=qa_counts["checked"],
            latency_s=hypothesis.latency_s,
            audio_duration_s=duration,
            rtf=rtf,
            peak_memory_mb=hypothesis.peak_memory_mb,
            peak_gpu_memory_mb=hypothesis.peak_gpu_memory_mb,
        )

    hyp_tokens = _build_hyp_tokens(hypothesis.words)
    ref_to_hyp, _, _, _ = align_words_time_constrained(ref_tokens, hyp_tokens, collar_s=collar_s)

    # Standard WER counts substitutions + deletions + insertions (including extra/duplicated words).
    wer: float | None = None
    if ref_tokens:
        edits, _, _, _ = _levenshtein_distance(
            [t["word"] for t in ref_tokens], [t["word"] for t in hyp_tokens]
        )
        wer = round(edits / len(ref_tokens), 4)
    elif hyp_tokens:
        wer = 1.0

    cpwer, tcpwer = _compute_cpwer_and_tcpwer(ref_tokens, hyp_tokens, collar_s=collar_s)

    # Group aligned reference words back by turn_idx
    words_by_turn: dict[int, list[tuple[dict[str, Any], str | None]]] = defaultdict(list)
    word_correct = 0
    word_wrong = 0
    word_unanswered = 0
    for idx, r_tok in enumerate(ref_tokens):
        h_idx = ref_to_hyp[idx]
        assigned_role: str | None = None
        if h_idx is not None and (
            not r_tok["is_critical"] or hyp_tokens[h_idx]["word"] == r_tok["word"]
        ):
            assigned_role = hyp_tokens[h_idx]["role"]
        if assigned_role is None or assigned_role == "unknown":
            word_unanswered += 1
        elif assigned_role == r_tok["role"]:
            word_correct += 1
        else:
            word_wrong += 1
        words_by_turn[int(r_tok["turn_idx"])].append((r_tok, assigned_role))

    turn_correct = 0
    turn_wrong = 0
    turn_unanswered = 0
    critical_wrong = 0
    critical_unanswered = 0

    for turn_idx, turn in enumerate(call.turns):
        if turn.ambiguous:
            continue
        entries = words_by_turn.get(turn_idx, [])
        n_words = len(entries)
        if n_words == 0:
            turn_unanswered += 1
            _record_subgroup(turn, "unanswered")
            continue

        # Check critical words first: wrong non-unknown role -> whole turn wrong;
        # missing or unknown critical word -> turn unanswered.
        crit_entries = [item for item in entries if item[0]["is_critical"]]
        if any(
            role is not None and role != "unknown" and role != turn.role for _, role in crit_entries
        ):
            turn_wrong += 1
            critical_wrong += 1
            _record_subgroup(turn, "wrong")
            continue

        if any(role is None or role == "unknown" for _, role in crit_entries):
            turn_unanswered += 1
            critical_unanswered += 1
            _record_subgroup(turn, "unanswered")
            continue

        # Otherwise require strict majority (> n_words / 2) of ALL reference words in the turn.
        role_counts = Counter(role for _, role in entries if role is not None and role != "unknown")
        majority_role: str | None = None
        for r, cnt in role_counts.items():
            if cnt > n_words / 2.0:
                majority_role = r
                break

        if majority_role is None:
            turn_unanswered += 1
            _record_subgroup(turn, "unanswered")
        elif majority_role == turn.role:
            turn_correct += 1
            _record_subgroup(turn, "correct")
        else:
            turn_wrong += 1
            _record_subgroup(turn, "wrong")

    return CallDiarizationEvalResult(
        call_id=call.call_id,
        recording_type=call.recording_type,
        split=call.split,
        ok=True,
        error=None,
        evaluable_turns=evaluable_turns,
        ambiguous_turns=ambiguous_turns,
        turn_correct=turn_correct,
        turn_wrong=turn_wrong,
        turn_unanswered=turn_unanswered,
        critical_wrong=critical_wrong,
        critical_unanswered=critical_unanswered,
        word_correct=word_correct,
        word_wrong=word_wrong,
        word_unanswered=word_unanswered,
        wer=wer,
        cpwer=cpwer,
        tcpwer=tcpwer,
        der=hypothesis.der,
        by_role=by_role,
        overlap_counts=overlap_counts,
        handover_counts=handover_counts,
        qa_right_speaker_and_evidence=qa_counts["right_speaker_and_evidence"],
        qa_false_deductions=qa_counts["false_deductions"],
        qa_not_evaluable=qa_counts["not_evaluable"],
        qa_free_passes=qa_counts["free_passes"],
        qa_total_checked=qa_counts["checked"],
        latency_s=hypothesis.latency_s,
        audio_duration_s=duration,
        rtf=rtf,
        peak_memory_mb=hypothesis.peak_memory_mb,
        peak_gpu_memory_mb=hypothesis.peak_gpu_memory_mb,
    )


def _merge_counts(dst: SubgroupCounts, src: SubgroupCounts) -> None:
    dst.evaluable_turns += src.evaluable_turns
    dst.correct += src.correct
    dst.wrong += src.wrong
    dst.unanswered += src.unanswered


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def summarize_diarization_eval(
    results: Sequence[CallDiarizationEvalResult],
) -> DiarizationEvalSummary:
    """Aggregate call-level results into overall and subgroup metrics."""
    total_calls = len(results)
    ok_calls = sum(1 for r in results if r.ok)
    failed_calls = total_calls - ok_calls
    evaluable_turns = sum(r.evaluable_turns for r in results)
    ambiguous_turns = sum(r.ambiguous_turns for r in results)
    turn_correct = sum(r.turn_correct for r in results)
    turn_wrong = sum(r.turn_wrong for r in results)
    turn_unanswered = sum(r.turn_unanswered for r in results)
    word_correct = sum(r.word_correct for r in results)
    word_wrong = sum(r.word_wrong for r in results)
    word_unanswered = sum(r.word_unanswered for r in results)

    answered_turns = turn_correct + turn_wrong
    correct_per_100 = round((turn_correct / evaluable_turns) * 100.0, 2) if evaluable_turns else 0.0
    wrong_per_100 = round((turn_wrong / evaluable_turns) * 100.0, 2) if evaluable_turns else 0.0
    unanswered_per_100 = (
        round((turn_unanswered / evaluable_turns) * 100.0, 2) if evaluable_turns else 0.0
    )
    error_rate_among_answered = (
        round(turn_wrong / answered_turns, 4) if answered_turns > 0 else None
    )
    coverage = round(answered_turns / evaluable_turns, 4) if evaluable_turns else 0.0

    answered_words = word_correct + word_wrong
    wder_fixed_role = round(word_wrong / answered_words, 4) if answered_words > 0 else None

    wers = [r.wer for r in results if r.wer is not None]
    cpwers = [r.cpwer for r in results if r.cpwer is not None]
    tcpwers = [r.tcpwer for r in results if r.tcpwer is not None]
    ders = [r.der for r in results if r.der is not None]
    latencies = [r.latency_s for r in results if r.latency_s is not None]
    rtfs = [r.rtf for r in results if r.rtf is not None]
    mems = [r.peak_memory_mb for r in results if r.peak_memory_mb is not None]
    gpu_mems = [r.peak_gpu_memory_mb for r in results if r.peak_gpu_memory_mb is not None]

    by_role: dict[str, SubgroupCounts] = {}
    by_recording_type: dict[str, SubgroupCounts] = {}
    overlap_stats = SubgroupCounts()
    handover_stats = SubgroupCounts()

    for r in results:
        for role, cnt in r.by_role.items():
            _merge_counts(by_role.setdefault(role, SubgroupCounts()), cnt)
        rec_cnt = by_recording_type.setdefault(r.recording_type, SubgroupCounts())
        rec_cnt.evaluable_turns += r.evaluable_turns
        rec_cnt.correct += r.turn_correct
        rec_cnt.wrong += r.turn_wrong
        rec_cnt.unanswered += r.turn_unanswered
        _merge_counts(overlap_stats, r.overlap_counts)
        _merge_counts(handover_stats, r.handover_counts)

    qa_audit = {
        "checked": sum(r.qa_total_checked for r in results),
        "right_speaker_and_evidence": sum(r.qa_right_speaker_and_evidence for r in results),
        "false_deductions": sum(r.qa_false_deductions for r in results),
        "not_evaluable": sum(r.qa_not_evaluable for r in results),
        "free_passes": sum(r.qa_free_passes for r in results),
    }

    p95 = _percentile(latencies, 95.0)
    return DiarizationEvalSummary(
        total_calls=total_calls,
        ok_calls=ok_calls,
        failed_calls=failed_calls,
        evaluable_turns=evaluable_turns,
        ambiguous_turns=ambiguous_turns,
        turn_correct=turn_correct,
        turn_wrong=turn_wrong,
        turn_unanswered=turn_unanswered,
        correct_per_100=correct_per_100,
        wrong_per_100=wrong_per_100,
        unanswered_per_100=unanswered_per_100,
        error_rate_among_answered=error_rate_among_answered,
        coverage=coverage,
        word_correct=word_correct,
        word_wrong=word_wrong,
        word_unanswered=word_unanswered,
        wder_fixed_role=wder_fixed_role,
        mean_wer=round(sum(wers) / len(wers), 4) if wers else None,
        mean_cpwer=round(sum(cpwers) / len(cpwers), 4) if cpwers else None,
        mean_tcpwer=round(sum(tcpwers) / len(tcpwers), 4) if tcpwers else None,
        mean_der=round(sum(ders) / len(ders), 4) if ders else None,
        critical_wrong=sum(r.critical_wrong for r in results),
        critical_unanswered=sum(r.critical_unanswered for r in results),
        by_role=by_role,
        by_recording_type=by_recording_type,
        overlap_stats=overlap_stats,
        handover_stats=handover_stats,
        qa_audit=qa_audit,
        p95_latency_s=round(p95, 4) if p95 is not None else None,
        mean_rtf=round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
        max_peak_memory_mb=round(max(mems), 2) if mems else None,
        max_peak_gpu_memory_mb=round(max(gpu_mems), 2) if gpu_mems else None,
    )


def evaluate_hypotheses(
    calls: Sequence[ReferenceCall],
    hypotheses: Sequence[CallHypothesis] | dict[str, CallHypothesis],
    *,
    run_id: str,
    preset: str = "custom",
    cold_start: bool = False,
    collar_s: float = 1.0,
) -> DiarizationEvalRun:
    """Evaluate a set of hypotheses against reference calls."""
    hyp_map = (
        dict(hypotheses) if isinstance(hypotheses, dict) else {h.call_id: h for h in hypotheses}
    )
    results: list[CallDiarizationEvalResult] = []
    for call in calls:
        hyp = hyp_map.get(call.call_id)
        if hyp is None:
            hyp = CallHypothesis(call_id=call.call_id, ok=False, error="missing_hypothesis")
        results.append(evaluate_call_fixed_roles(call, hyp, collar_s=collar_s))

    return DiarizationEvalRun(
        run_id=run_id,
        preset=preset,
        timestamp=datetime.now(UTC).isoformat(),
        cold_start=cold_start,
        calls=results,
        summary=summarize_diarization_eval(results),
    )


def _paired_error_reduction_bootstrap(
    paired: list[tuple[CallDiarizationEvalResult, CallDiarizationEvalResult]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """95% paired call-level bootstrap interval on error reduction per 100 turns."""
    if len(paired) < 2:
        return None
    rng = random.Random(seed)
    n = len(paired)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        sample = [paired[rng.randrange(n)] for _ in range(n)]
        b_eval = sum(b.evaluable_turns for b, _ in sample)
        c_eval = sum(c.evaluable_turns for _, c in sample)
        if b_eval == 0 or c_eval == 0:
            continue
        b_err = (sum(b.turn_wrong for b, _ in sample) / b_eval) * 100.0
        c_err = (sum(c.turn_wrong for _, c in sample) / c_eval) * 100.0
        diffs.append(b_err - c_err)
    if not diffs:
        return None
    diffs.sort()
    lo_idx = max(0, int(0.025 * len(diffs)))
    hi_idx = min(len(diffs) - 1, int(0.975 * len(diffs)))
    return round(diffs[lo_idx], 4), round(diffs[hi_idx], 4)


def _check_subgroup_degradations(
    base_map: dict[str, SubgroupCounts],
    cand_map: dict[str, SubgroupCounts],
    prefix: str,
    *,
    min_turns: int = 5,
    max_regression_pp: float = 5.0,
) -> list[str]:
    degraded: list[str] = []
    for key, base_cnt in base_map.items():
        cand_cnt = cand_map.get(key)
        if (
            cand_cnt is None
            or base_cnt.evaluable_turns < min_turns
            or cand_cnt.evaluable_turns < min_turns
        ):
            continue
        err_delta = cand_cnt.wrong_per_100 - base_cnt.wrong_per_100
        corr_delta = cand_cnt.correct_per_100 - base_cnt.correct_per_100
        if err_delta > max_regression_pp or corr_delta < -max_regression_pp:
            degraded.append(f"{prefix}:{key}")
    return degraded


def compare_diarization_runs(
    baseline: DiarizationEvalRun,
    candidate: DiarizationEvalRun,
    *,
    speed_only: bool = False,
    min_relative_error_reduction: float = 0.20,
    max_coverage_drop: float = 0.02,
    max_wer_increase: float = 0.01,
    max_latency_ratio: float = 1.25,
    n_bootstrap: int = 2000,
    seed: int = 42,
    min_paired_calls: int = 5,
    min_evaluable_turns: int = 15,
    require_test_split: bool = False,
) -> DiarizationComparisonReport:
    """Compare *candidate* against *baseline* under the P1 decision rule."""
    base_by_id = {c.call_id: c for c in baseline.calls}
    cand_by_id = {c.call_id: c for c in candidate.calls}
    common_ids = [cid for cid in base_by_id if cid in cand_by_id]
    paired = [(base_by_id[cid], cand_by_id[cid]) for cid in common_ids]

    base_sum = summarize_diarization_eval([b for b, _ in paired]) if paired else baseline.summary
    cand_sum = summarize_diarization_eval([c for _, c in paired]) if paired else candidate.summary

    rel_err_red: float | None = None
    if base_sum.wrong_per_100 > 0:
        rel_err_red = round(
            (base_sum.wrong_per_100 - cand_sum.wrong_per_100) / base_sum.wrong_per_100, 4
        )

    ci_95 = _paired_error_reduction_bootstrap(paired, n_bootstrap=n_bootstrap, seed=seed)
    correct_delta = round(cand_sum.correct_per_100 - base_sum.correct_per_100, 4)
    coverage_delta = round(cand_sum.coverage - base_sum.coverage, 4)
    wer_delta = (
        round(cand_sum.mean_wer - base_sum.mean_wer, 4)
        if cand_sum.mean_wer is not None and base_sum.mean_wer is not None
        else None
    )
    latency_ratio = (
        round(cand_sum.p95_latency_s / base_sum.p95_latency_s, 4)
        if cand_sum.p95_latency_s is not None
        and base_sum.p95_latency_s is not None
        and base_sum.p95_latency_s > 0
        else None
    )
    new_critical_wrong = sum(max(0, c.critical_wrong - b.critical_wrong) for b, c in paired)

    degraded_subgroups: list[str] = []
    degraded_subgroups.extend(
        _check_subgroup_degradations(base_sum.by_role, cand_sum.by_role, "role")
    )
    degraded_subgroups.extend(
        _check_subgroup_degradations(
            base_sum.by_recording_type, cand_sum.by_recording_type, "recording_type"
        )
    )
    degraded_subgroups.extend(
        _check_subgroup_degradations(
            {"overlap": base_sum.overlap_stats, "handover": base_sum.handover_stats},
            {"overlap": cand_sum.overlap_stats, "handover": cand_sum.handover_stats},
            "scenario",
        )
    )

    reasons: list[str] = []
    if len(paired) != len(baseline.calls) or len(paired) != len(candidate.calls):
        reasons.append("unpaired_or_duplicate_calls")
    if any(b.evaluable_turns != c.evaluable_turns or b.split != c.split for b, c in paired):
        reasons.append("reference_mismatch")
    if len({b.split for b, _ in paired}) > 1:
        reasons.append("mixed_dev_and_test")
    if any(not c.ok and b.ok for b, c in paired):
        reasons.append("candidate_dropped_call")
    if any(
        c.qa_false_deductions > b.qa_false_deductions or c.qa_free_passes > b.qa_free_passes
        for b, c in paired
    ):
        reasons.append("new_qa_errors")
    if any(c.critical_unanswered > b.critical_unanswered for b, c in paired):
        reasons.append("new_unanswered_critical_turns")
    if any(
        b.wer is None or c.wer is None or b.latency_s is None or c.latency_s is None
        for b, c in paired
    ):
        reasons.append("missing_wer_or_latency")
    # AUD-05: zero/negative latency or WER is an invalid measurement, not a
    # free pass. Previously latency_s=0 made p95 ratio None and skipped check.
    if any(
        (b.latency_s is not None and b.latency_s <= 0)
        or (c.latency_s is not None and c.latency_s <= 0)
        or (b.wer is not None and not (b.wer >= 0.0))
        or (c.wer is not None and not (c.wer >= 0.0))
        for b, c in paired
    ):
        reasons.append("invalid_latency_or_wer_measurement")
    if paired and latency_ratio is None and not speed_only:
        reasons.append("missing_p95_latency")
    # AUD-04: insufficient evidence can never accept, however clean it looks.
    if len(paired) < min_paired_calls:
        reasons.append(f"insufficient_paired_calls:{len(paired)}<{min_paired_calls}")
    total_evaluable = sum(b.evaluable_turns for b, _ in paired)
    if total_evaluable < min_evaluable_turns:
        reasons.append(f"insufficient_evaluable_turns:{total_evaluable}<{min_evaluable_turns}")
    if require_test_split and any(b.split != "test" for b, _ in paired):
        reasons.append("locked_test_split_required")
    if not paired:
        reasons.append("no_paired_calls")
    if cand_sum.failed_calls > base_sum.failed_calls:
        reasons.append(f"new_failed_calls:{cand_sum.failed_calls - base_sum.failed_calls}")
    if new_critical_wrong > 0:
        reasons.append(f"new_critical_wrong:{new_critical_wrong}")
    if coverage_delta < -max_coverage_drop - 1e-9:
        reasons.append(f"coverage_drop:{coverage_delta:.4f}")
    if wer_delta is not None and wer_delta > max_wer_increase + 1e-9:
        reasons.append(f"wer_increase:{wer_delta:.4f}")
    if degraded_subgroups:
        reasons.append(f"degraded_subgroups:{','.join(degraded_subgroups)}")

    if speed_only:
        if latency_ratio is None or latency_ratio > 0.80 + 1e-9:
            reasons.append("p95_latency_reduction_below_20pct")
        if cand_sum.wrong_per_100 > base_sum.wrong_per_100 + 1e-9:
            reasons.append("quality_error_regression")
        if cand_sum.correct_per_100 < base_sum.correct_per_100 - 1e-9:
            reasons.append("quality_correct_regression")
    else:
        if latency_ratio is not None and latency_ratio > max_latency_ratio + 1e-9:
            reasons.append(f"p95_latency_ratio:{latency_ratio:.4f}")
        if base_sum.wrong_per_100 > 0:
            # Reject reductions achieved solely by moving mistakes into UNKNOWN.
            if correct_delta <= 0.0:
                reasons.append("no_increase_in_correct_per_100")
            if rel_err_red is None or rel_err_red < min_relative_error_reduction - 1e-9:
                reasons.append(f"relative_error_reduction_below_{min_relative_error_reduction:.2f}")
            if ci_95 is None or ci_95[0] <= 0.0:
                reasons.append(f"bootstrap_ci_includes_zero:{ci_95}")
        else:
            if coverage_delta <= 0.0 or cand_sum.turn_wrong or correct_delta <= 0.0:
                reasons.append("zero_baseline_error_requires_coverage_gain")

    return DiarizationComparisonReport(
        timestamp=datetime.now(UTC).isoformat(),
        baseline_name=baseline.run_id,
        candidate_name=candidate.run_id,
        speed_only=speed_only,
        paired_calls=len(paired),
        baseline_summary=base_sum,
        candidate_summary=cand_sum,
        relative_error_reduction=rel_err_red,
        error_reduction_ci_95=ci_95,
        correct_per_100_delta=correct_delta,
        coverage_delta=coverage_delta,
        wer_delta=wer_delta,
        p95_latency_ratio=latency_ratio,
        new_critical_wrong=new_critical_wrong,
        degraded_subgroups=degraded_subgroups,
        accepted=len(reasons) == 0,
        rejection_reasons=reasons,
    )


def hypothesis_words_from_segments(
    segments: Sequence[dict[str, Any] | Any],
    role_map: dict[str, str] | None = None,
) -> list[HypothesisWord]:
    """Extract normalized HypothesisWord tokens from ASR/pipeline segments."""
    out: list[HypothesisWord] = []
    for seg in segments:
        if isinstance(seg, dict):
            sp = seg.get("speaker")
            text = str(seg.get("text", "") or "")
            s_start = seg.get("start")
            s_end = seg.get("end")
            words = seg.get("words") or []
        else:
            sp = getattr(seg, "speaker", None)
            text = str(getattr(seg, "text", "") or "")
            s_start = getattr(seg, "start", None)
            s_end = getattr(seg, "end", None)
            words = getattr(seg, "words", None) or []

        resolved_role = speaker_role(sp, role_map)
        if words:
            for w in words:
                if isinstance(w, dict):
                    w_txt = str(w.get("word", "") or "")
                    w_start = w.get("start", s_start)
                    w_end = w.get("end", s_end)
                    w_sp = w.get("speaker") or sp
                else:
                    w_txt = str(getattr(w, "word", "") or "")
                    w_start = getattr(w, "start", s_start)
                    w_end = getattr(w, "end", s_end)
                    w_sp = getattr(w, "speaker", None) or sp
                w_role = speaker_role(w_sp, role_map)
                if w_txt.strip():
                    out.append(
                        HypothesisWord(
                            word=w_txt,
                            role=w_role,
                            start=float(w_start) if w_start is not None else None,
                            end=float(w_end) if w_end is not None else None,
                            speaker=str(w_sp) if w_sp is not None else None,
                        )
                    )
        else:
            raw_tokens = [tok for tok in text.split() if tok.strip()]
            n = len(raw_tokens)
            for idx, tok in enumerate(raw_tokens):
                w_start = None
                w_end = None
                if s_start is not None and s_end is not None:
                    st = float(s_start)
                    en = float(s_end)
                    dur = max(0.0, en - st)
                    w_start = st + (dur * idx / max(1, n))
                    w_end = st + (dur * (idx + 1) / max(1, n))
                out.append(
                    HypothesisWord(
                        word=tok,
                        role=resolved_role,
                        start=w_start,
                        end=w_end,
                        speaker=str(sp) if sp is not None else None,
                    )
                )
    return out


def save_diarization_comparison_report(
    report: DiarizationComparisonReport,
    output_path: str | Path,
) -> Path:
    """Persist comparison report JSON locally without raw transcript text."""
    path = Path(output_path)
    os.makedirs(path.parent or Path("."), exist_ok=True)
    payload = report.model_dump(mode="json")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_reference_calls(path: str | Path) -> list[ReferenceCall]:
    """Load ReferenceCall definitions from a JSON or YAML file."""
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text) or []
    else:
        data = json.loads(raw_text)
    if isinstance(data, dict) and "calls" in data:
        data = data["calls"]
    return [ReferenceCall.model_validate(item) for item in data]


__all__ = [
    "ABSTAIN_REFERENCE_BASELINE",
    "CallDiarizationEvalResult",
    "CallHypothesis",
    "DiarizationComparisonReport",
    "DiarizationEvalRun",
    "DiarizationEvalSummary",
    "FROZEN_LOCAL_BASELINE",
    "HypothesisWord",
    "QaExpectation",
    "ReferenceCall",
    "ReferenceTurn",
    "SubgroupCounts",
    "align_words_time_constrained",
    "compare_diarization_runs",
    "evaluate_call_fixed_roles",
    "evaluate_hypotheses",
    "hypothesis_words_from_segments",
    "load_reference_calls",
    "save_diarization_comparison_report",
    "summarize_diarization_eval",
]
