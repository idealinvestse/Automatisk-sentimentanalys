"""Independent coaching_v2 evaluation, dual-coach calibration, and release gate (PR 10).

Enforces strict separation between:
1. Offline calibration / expert adjudication (never merged into agent history).
2. Approved, human-verified locked test material outside Git vs. barred synthetic,
   overlapping sentiment, or machine-draft sources.
3. Stage 1 (frozen transcript & roles) vs. Stage 2 (audio end-to-end) comparisons.
4. Technical safety guarantees vs. statistically proven quality gains.

All persisted JSON reports are privacy-safe (zero transcript text or raw quotes).
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DecisionState = Literal["passed", "failed", "not_applicable", "not_evaluable"]
DECISION_STATES: tuple[DecisionState, ...] = (
    "passed",
    "failed",
    "not_applicable",
    "not_evaluable",
)
BlindDimension = Literal[
    "correctness",
    "concrete_exercise",
    "relevance",
    "tone",
    "follow_up_actionability",
]
BLIND_DIMENSIONS: tuple[BlindDimension, ...] = (
    "correctness",
    "concrete_exercise",
    "relevance",
    "tone",
    "follow_up_actionability",
)

TECHNICAL_SAFETY_VS_QUALITY_NOTE = (
    "Teknisk säkerhetsvinst redovisas separat och utgör inte i sig bevisad "
    "kvalitetsförbättring på låst mänskligt testurval."
)


class StratificationTags(BaseModel):
    """Required call stratification metadata without any transcript text."""

    model_config = ConfigDict(extra="forbid")

    call_type: str
    audio_quality: Literal["good", "noisy", "degraded"] = "good"
    abrupt_ending: bool = False
    handover: bool = False
    multi_need: bool = False
    uncertain_ending: bool = False

    @field_validator("call_type")
    @classmethod
    def _clean_call_type(cls, v: str) -> str:
        cleaned = (v or "").strip().lower()
        if not cleaned:
            raise ValueError("Stratification call_type must not be empty")
        return cleaned


class CoachRating(BaseModel):
    """Independent blind human calibration score; isolated from agent history."""

    model_config = ConfigDict(extra="forbid")

    coach_id: str
    call_id: str
    criterion_id: str
    decision: DecisionState
    calibration_only: bool = True

    @field_validator("coach_id", "call_id", "criterion_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Rating identifier must not be empty")
        return cleaned

    @field_validator("calibration_only")
    @classmethod
    def _must_stay_calibration_only(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("CoachRating must keep calibration_only=True")
        return v


class AdjudicationRecord(BaseModel):
    """Expert tie-breaker resolving coach disagreement or marking not_evaluable."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    criterion_id: str
    expert_id: str
    final_decision: DecisionState
    reason_code: str

    @field_validator("call_id", "criterion_id", "expert_id", "reason_code")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Adjudication field must not be empty")
        return cleaned


class CoachingEvalCase(BaseModel):
    """Benchmark case carrying split provenance, grouping, stratification, and gold labels."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    group_id: str
    callback_chain_id: str | None = None
    content_fingerprint: str
    split: Literal["dev", "test"]
    source_type: Literal[
        "approved_local_human_verified",
        "synthetic",
        "overlap_sentiment_dataset",
        "r08_candidate_draft",
    ]
    annotation_status: Literal["draft", "human_verified"] = "draft"
    locked: bool = False
    transcript_version: str
    role_map_version: str
    stratification: StratificationTags
    expected_decisions: dict[str, DecisionState]
    critical_case: bool = False

    @field_validator(
        "call_id", "group_id", "content_fingerprint", "transcript_version", "role_map_version"
    )
    @classmethod
    def _non_empty(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Case identifier/version must not be empty")
        return cleaned


class CoachingCaseRunOutput(BaseModel):
    """Privacy-safe per-call model output used for baseline vs candidate comparison."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    stage: Literal["frozen_transcript", "audio_end_to_end"] = "frozen_transcript"
    ok: bool = True
    error_code: str | None = None
    transcript_version: str
    role_map_version: str
    scorecard_version: str
    prompt_version: str | None = None
    predicted_decisions: dict[str, DecisionState] = Field(default_factory=dict)
    verified_quotes: int = Field(default=0, ge=0)
    total_quotes: int = Field(default=0, ge=0)
    right_role_quotes: int = Field(default=0, ge=0)
    surviving_fabricated_quotes: int = Field(default=0, ge=0)
    misattributed_agent: bool = False
    policy_violation: bool = False
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_s: float | None = Field(default=None, ge=0.0)
    llm_calls: int = Field(default=0, ge=0)


class BlindRecommendationVote(BaseModel):
    """Blind randomized coach comparison across baseline, candidate, and tie."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    coach_id: str
    shown_order: Literal["base_first", "cand_first"]
    winner: Literal["candidate", "baseline", "tie"]
    scores_candidate: dict[BlindDimension, int]
    scores_baseline: dict[BlindDimension, int]

    @field_validator("scores_candidate", "scores_baseline")
    @classmethod
    def _validate_scores(cls, v: dict[BlindDimension, int]) -> dict[BlindDimension, int]:
        for dim in BLIND_DIMENSIONS:
            if dim not in v:
                raise ValueError(f"Missing blind preference score dimension: {dim}")
            val = int(v[dim])
            if val < 1 or val > 5:
                raise ValueError(f"Blind score for {dim} must be in [1, 5], got {val}")
        return v


def validate_split_hygiene(
    cases: Sequence[CoachingEvalCase],
    *,
    target_split: Literal["dev", "test", "all"] = "test",
) -> list[str]:
    """Validate group split isolation, deduplication, and approved provenance."""
    violations: list[str] = []

    def _add(code: str) -> None:
        if code not in violations:
            violations.append(code)

    dev_groups = {c.group_id for c in cases if c.split == "dev"}
    test_groups = {c.group_id for c in cases if c.split == "test"}
    if dev_groups & test_groups:
        _add("group_overlap")

    dev_chains = {c.callback_chain_id for c in cases if c.split == "dev" and c.callback_chain_id}
    test_chains = {c.callback_chain_id for c in cases if c.split == "test" and c.callback_chain_id}
    if dev_chains & test_chains:
        _add("callback_chain_overlap")

    dev_fps = {c.content_fingerprint for c in cases if c.split == "dev"}
    test_fps = {c.content_fingerprint for c in cases if c.split == "test"}
    if dev_fps & test_fps:
        _add("duplicate_fingerprint")

    seen_ids: set[str] = set()
    seen_test_fps: set[str] = set()
    for c in cases:
        if c.call_id in seen_ids:
            _add("duplicate_call_id")
        seen_ids.add(c.call_id)
        if c.split == "test":
            if c.content_fingerprint in seen_test_fps:
                _add("duplicate_fingerprint")
            seen_test_fps.add(c.content_fingerprint)

    checked = [c for c in cases if target_split == "all" or c.split == target_split]
    for c in checked:
        if c.source_type == "synthetic":
            _add("synthetic_not_allowed")
        elif c.source_type == "overlap_sentiment_dataset":
            _add("overlap_dataset_not_allowed")
        elif c.source_type == "r08_candidate_draft":
            _add("r08_draft_not_allowed")
        if c.annotation_status != "human_verified" or not c.locked:
            _add("unlocked_or_unverified")

    return violations


def _cohens_kappa(matrix: dict[str, dict[str, int]]) -> float | None:
    total = sum(sum(row.values()) for row in matrix.values())
    if total == 0:
        return None
    observed = sum(matrix[s][s] for s in DECISION_STATES)
    p_o = observed / total
    p_e = 0.0
    for s in DECISION_STATES:
        row_sum = sum(matrix[s].values())
        col_sum = sum(matrix[r][s] for r in DECISION_STATES)
        p_e += (row_sum * col_sum) / (total * total)
    if abs(1.0 - p_e) <= 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_coach_agreement(
    ratings: Sequence[CoachRating],
    adjudications: Sequence[AdjudicationRecord] = (),
) -> dict[str, Any]:
    """Compute per-criterion inter-rater Cohen's kappa and adjudication stats."""
    grouped: dict[tuple[str, str], dict[str, DecisionState]] = defaultdict(dict)
    for r in ratings:
        grouped[(r.call_id, r.criterion_id)][r.coach_id] = r.decision

    adj_map: dict[tuple[str, str], AdjudicationRecord] = {
        (a.call_id, a.criterion_id): a for a in adjudications
    }

    crit_matrices: dict[str, dict[str, dict[str, int]]] = {}
    crit_counts: dict[str, dict[str, int]] = {}
    overall_matrix: dict[str, dict[str, int]] = {
        a: dict.fromkeys(DECISION_STATES, 0) for a in DECISION_STATES
    }
    disagreements: list[dict[str, Any]] = []
    pairs_total = 0
    agreements_total = 0

    for (call_id, crit_id), coach_map in sorted(grouped.items()):
        if len(coach_map) < 2:
            continue
        coach_ids = sorted(coach_map)[:2]
        d1 = coach_map[coach_ids[0]]
        d2 = coach_map[coach_ids[1]]
        mat = crit_matrices.setdefault(
            crit_id, {a: dict.fromkeys(DECISION_STATES, 0) for a in DECISION_STATES}
        )
        cnt = crit_counts.setdefault(crit_id, {"pairs": 0, "agreements": 0, "disagreements": 0})
        mat[d1][d2] += 1
        overall_matrix[d1][d2] += 1
        pairs_total += 1
        cnt["pairs"] += 1
        if d1 == d2:
            agreements_total += 1
            cnt["agreements"] += 1
        else:
            cnt["disagreements"] += 1
            adj = adj_map.get((call_id, crit_id))
            disagreements.append(
                {
                    "call_id": call_id,
                    "criterion_id": crit_id,
                    "decisions": sorted([d1, d2]),
                    "adjudicated": adj is not None,
                    "final_decision": adj.final_decision if adj else None,
                    "reason_code": adj.reason_code if adj else None,
                }
            )

    by_criterion: dict[str, dict[str, Any]] = {}
    for crit_id, cnt in sorted(crit_counts.items()):
        p = cnt["pairs"]
        by_criterion[crit_id] = {
            "pairs": p,
            "agreements": cnt["agreements"],
            "disagreements": cnt["disagreements"],
            "raw_agreement": round(cnt["agreements"] / p, 4) if p > 0 else None,
            "cohens_kappa": _cohens_kappa(crit_matrices[crit_id]),
        }

    insufficient_adj = sum(1 for a in adjudications if a.final_decision == "not_evaluable")
    return {
        "separated_from_agent_history": True,
        "total_pairs": pairs_total,
        "total_agreements": agreements_total,
        "total_disagreements": pairs_total - agreements_total,
        "raw_agreement": round(agreements_total / pairs_total, 4) if pairs_total > 0 else None,
        "overall_cohens_kappa": _cohens_kappa(overall_matrix),
        "by_criterion": by_criterion,
        "adjudicated_count": len(adjudications),
        "adjudicated_insufficient_count": insufficient_adj,
        "disagreements": disagreements,
    }


def build_blind_preference_packet(
    call_ids: Sequence[str],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create randomized A/B comparison slots hiding baseline vs candidate identity."""
    rng = random.Random(seed)
    packet: list[dict[str, Any]] = []
    for cid in call_ids:
        order: Literal["base_first", "cand_first"] = rng.choice(["base_first", "cand_first"])
        packet.append(
            {
                "call_id": cid,
                "shown_order": order,
                "slot_a_label": "Förslag A",
                "slot_b_label": "Förslag B",
            }
        )
    return packet


def evaluate_blind_preferences(
    votes: Sequence[BlindRecommendationVote],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    min_pairs: int = 10,
) -> dict[str, Any]:
    """Evaluate blind A/B preference votes (candidate vs baseline vs tie) with paired CI."""
    total = len(votes)
    cand_wins = sum(1 for v in votes if v.winner == "candidate")
    base_wins = sum(1 for v in votes if v.winner == "baseline")
    ties = sum(1 for v in votes if v.winner == "tie")
    decisive = cand_wins + base_wins

    by_call: dict[str, list[float]] = defaultdict(list)
    dim_cand: dict[BlindDimension, list[int]] = {d: [] for d in BLIND_DIMENSIONS}
    dim_base: dict[BlindDimension, list[int]] = {d: [] for d in BLIND_DIMENSIONS}
    for v in votes:
        val = 1.0 if v.winner == "candidate" else (-1.0 if v.winner == "baseline" else 0.0)
        by_call[v.call_id].append(val)
        for d in BLIND_DIMENSIONS:
            dim_cand[d].append(v.scores_candidate[d])
            dim_base[d].append(v.scores_baseline[d])

    call_means = [sum(vals) / len(vals) for vals in by_call.values() if vals]
    ci_95: tuple[float, float] | None = None
    if len(call_means) >= 2:
        rng = random.Random(seed)
        n = len(call_means)
        samples: list[float] = []
        for _ in range(n_bootstrap):
            draw = [call_means[rng.randrange(n)] for _ in range(n)]
            samples.append(sum(draw) / n)
        samples.sort()
        lo = max(0, int(0.025 * len(samples)))
        hi = min(len(samples) - 1, int(0.975 * len(samples)))
        ci_95 = (round(samples[lo], 4), round(samples[hi], 4))

    net_delta = round((cand_wins - base_wins) / total, 4) if total > 0 else None
    dimension_means = {
        d: {
            "candidate": round(sum(dim_cand[d]) / len(dim_cand[d]), 3) if dim_cand[d] else None,
            "baseline": round(sum(dim_base[d]) / len(dim_base[d]), 3) if dim_base[d] else None,
        }
        for d in BLIND_DIMENSIONS
    }
    supported = bool(
        total >= min_pairs and ci_95 is not None and ci_95[0] > 0.0 and cand_wins > base_wins
    )
    return {
        "total_votes": total,
        "paired_calls": len(call_means),
        "candidate_wins": cand_wins,
        "baseline_wins": base_wins,
        "ties": ties,
        "candidate_win_rate_incl_ties": round(cand_wins / total, 4) if total > 0 else None,
        "candidate_preference_share_half_ties": round((cand_wins + 0.5 * ties) / total, 4)
        if total > 0
        else None,
        "candidate_win_rate_excl_ties": round(cand_wins / decisive, 4) if decisive > 0 else None,
        "net_preference_delta": net_delta,
        "net_preference_ci_95": list(ci_95) if ci_95 is not None else None,
        "statistically_supported": supported,
        "dimension_means": dimension_means,
    }


def required_sample_size_for_error_rate(
    baseline_error_rate: float,
    target_abs_reduction: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute required sample size per arm from baseline error rate before opening test."""
    if not (0.0 < baseline_error_rate < 1.0):
        raise ValueError("baseline_error_rate must lie strictly in (0, 1)")
    if not (0.0 < target_abs_reduction <= baseline_error_rate):
        raise ValueError("target_abs_reduction must satisfy 0 < reduction <= baseline_error_rate")
    norm = NormalDist()
    z_alpha = norm.inv_cdf(1.0 - alpha / 2.0)
    z_beta = norm.inv_cdf(power)
    p1 = baseline_error_rate
    p2 = max(1e-6, p1 - target_abs_reduction)
    p_bar = 0.5 * (p1 + p2)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    return int(math.ceil(num / ((p1 - p2) ** 2)))


def _empty_4x4() -> dict[str, dict[str, int]]:
    return {g: dict.fromkeys(DECISION_STATES, 0) for g in DECISION_STATES}


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return ordered[idx]


def _update_bucket(
    bucket: dict[str, int],
    *,
    gold: DecisionState,
    pred: DecisionState,
) -> None:
    if gold not in {"passed", "failed"}:
        if pred in {"passed", "failed"}:
            bucket["spurious_not_applicable"] += 1
        return
    bucket["opportunities"] += 1
    if pred == "not_evaluable":
        bucket["abstained"] += 1
    elif pred == gold:
        bucket["answered"] += 1
        bucket["correct"] += 1
    else:
        bucket["answered"] += 1
        bucket["wrong"] += 1
        if gold == "failed" and pred == "passed":
            bucket["false_approvals"] += 1
        elif gold == "passed" and pred == "failed":
            bucket["false_deductions"] += 1


def evaluate_coaching_run(
    cases: Sequence[CoachingEvalCase],
    outputs: Sequence[CoachingCaseRunOutput] | dict[str, CoachingCaseRunOutput],
    *,
    run_id: str,
    stage: Literal["frozen_transcript", "audio_end_to_end"] = "frozen_transcript",
) -> dict[str, Any]:
    """Evaluate predictions across 4x4 confusion matrices, subgroups, quotes, cost & latency."""
    if isinstance(outputs, dict):
        out_map = dict(outputs)
    else:
        out_map = {o.call_id: o for o in outputs if o.stage == stage}

    crit_cm: dict[str, dict[str, dict[str, int]]] = {}
    crit_stats: dict[str, dict[str, int]] = {}
    subgroup_stats: dict[str, dict[str, int]] = {}

    overall_cm = _empty_4x4()
    total_bucket = {
        "opportunities": 0,
        "answered": 0,
        "abstained": 0,
        "correct": 0,
        "wrong": 0,
        "false_approvals": 0,
        "false_deductions": 0,
        "spurious_not_applicable": 0,
    }
    closure_control_bucket = dict(total_bucket)

    per_call_metrics: list[dict[str, Any]] = []
    verified_quotes = 0
    total_quotes = 0
    right_role_quotes = 0
    fabricated_quotes = 0
    misattributed_agents = 0
    policy_violations = 0
    critical_case_failures = 0
    total_cost = 0.0
    total_llm_calls = 0
    latencies: list[float] = []
    ok_calls = 0

    for case in cases:
        out = out_map.get(case.call_id)
        call_opps = 0
        call_wrong = 0
        call_corr = 0
        call_abs = 0
        call_ok = bool(out is not None and out.ok)
        if call_ok and out is not None:
            ok_calls += 1
            verified_quotes += out.verified_quotes
            total_quotes += out.total_quotes
            right_role_quotes += out.right_role_quotes
            fabricated_quotes += out.surviving_fabricated_quotes
            if out.misattributed_agent:
                misattributed_agents += 1
            if out.policy_violation:
                policy_violations += 1
            total_cost += out.cost_usd
            total_llm_calls += out.llm_calls
            if out.latency_s is not None:
                latencies.append(out.latency_s)

        sub_keys = [
            f"call_type:{case.stratification.call_type}",
            f"audio_quality:{case.stratification.audio_quality}",
            f"abrupt_ending:{str(case.stratification.abrupt_ending).lower()}",
            f"handover:{str(case.stratification.handover).lower()}",
            f"multi_need:{str(case.stratification.multi_need).lower()}",
            f"uncertain_ending:{str(case.stratification.uncertain_ending).lower()}",
        ]

        call_failed_critical = False
        for crit_id, gold in case.expected_decisions.items():
            pred: DecisionState = (
                out.predicted_decisions.get(crit_id, "not_evaluable")
                if (call_ok and out is not None)
                else "not_evaluable"
            )
            cm = crit_cm.setdefault(crit_id, _empty_4x4())
            cm[gold][pred] += 1
            overall_cm[gold][pred] += 1

            cs = crit_stats.setdefault(
                crit_id,
                {
                    "opportunities": 0,
                    "answered": 0,
                    "abstained": 0,
                    "correct": 0,
                    "wrong": 0,
                    "false_approvals": 0,
                    "false_deductions": 0,
                    "spurious_not_applicable": 0,
                    "tp_pass": 0,
                    "tp_fail": 0,
                },
            )
            _update_bucket(cs, gold=gold, pred=pred)
            if gold == "passed" and pred == "passed":
                cs["tp_pass"] += 1
            elif gold == "failed" and pred == "failed":
                cs["tp_fail"] += 1
            _update_bucket(total_bucket, gold=gold, pred=pred)
            if "closure" in crit_id or "control" in crit_id or crit_id in {"C4", "C8", "C9"}:
                _update_bucket(closure_control_bucket, gold=gold, pred=pred)

            if gold in {"passed", "failed"}:
                call_opps += 1
                if pred == "not_evaluable":
                    call_abs += 1
                elif pred == gold:
                    call_corr += 1
                else:
                    call_wrong += 1
                    if case.critical_case:
                        call_failed_critical = True

            for sk in sub_keys:
                sb = subgroup_stats.setdefault(
                    sk,
                    {
                        "opportunities": 0,
                        "answered": 0,
                        "abstained": 0,
                        "correct": 0,
                        "wrong": 0,
                        "false_approvals": 0,
                        "false_deductions": 0,
                        "spurious_not_applicable": 0,
                    },
                )
                _update_bucket(sb, gold=gold, pred=pred)

        if case.critical_case and (call_failed_critical or not call_ok):
            critical_case_failures += 1

        per_call_metrics.append(
            {
                "call_id": case.call_id,
                "critical_case": case.critical_case,
                "ok": call_ok,
                "opportunities": call_opps,
                "answered": call_corr + call_wrong,
                "abstained": call_abs,
                "correct": call_corr,
                "wrong": call_wrong,
                "critical_failed": call_failed_critical,
            }
        )

    by_criterion: dict[str, dict[str, Any]] = {}
    for crit_id, cs in sorted(crit_stats.items()):
        opps = cs["opportunities"]
        ans = cs["answered"]
        corr = cs["correct"]
        wrong = cs["wrong"]
        fa = cs["false_approvals"]
        fd = cs["false_deductions"]
        tp_pass = cs["tp_pass"]
        tp_fail = cs["tp_fail"]
        gold_pass = sum(crit_cm[crit_id]["passed"].values())
        gold_fail = sum(crit_cm[crit_id]["failed"].values())
        precision = round(tp_pass / (tp_pass + fa), 4) if (tp_pass + fa) > 0 else None
        recall = round(tp_pass / gold_pass, 4) if gold_pass > 0 else None
        fail_precision = round(tp_fail / (tp_fail + fd), 4) if (tp_fail + fd) > 0 else None
        fail_recall = round(tp_fail / gold_fail, 4) if gold_fail > 0 else None
        by_criterion[crit_id] = {
            "confusion_matrix": crit_cm[crit_id],
            "opportunities": opps,
            "answered": ans,
            "abstained": cs["abstained"],
            "correct": corr,
            "wrong": wrong,
            "false_approvals": fa,
            "false_deductions": fd,
            "precision": precision,
            "recall": recall,
            "fail_precision": fail_precision,
            "fail_recall": fail_recall,
            "coverage": round(ans / opps, 4) if opps > 0 else None,
            "wrong_per_100": round((wrong / opps) * 100.0, 2) if opps > 0 else 0.0,
            "correct_per_100": round((corr / opps) * 100.0, 2) if opps > 0 else 0.0,
        }

    subgroups_summary = {
        sk: {
            "opportunities": sb["opportunities"],
            "answered": sb["answered"],
            "abstained": sb["abstained"],
            "correct": sb["correct"],
            "wrong": sb["wrong"],
            "coverage": round(sb["answered"] / sb["opportunities"], 4)
            if sb["opportunities"] > 0
            else None,
            "wrong_per_100": round((sb["wrong"] / sb["opportunities"]) * 100.0, 2)
            if sb["opportunities"] > 0
            else 0.0,
            "correct_per_100": round((sb["correct"] / sb["opportunities"]) * 100.0, 2)
            if sb["opportunities"] > 0
            else 0.0,
        }
        for sk, sb in sorted(subgroup_stats.items())
    }

    opps = total_bucket["opportunities"]
    ans = total_bucket["answered"]
    corr = total_bucket["correct"]
    wrong = total_bucket["wrong"]
    p95 = _percentile(latencies, 95.0)
    cc_opps = closure_control_bucket["opportunities"]
    return {
        "run_id": run_id,
        "stage": stage,
        "total_calls": len(cases),
        "ok_calls": ok_calls,
        "failed_calls": len(cases) - ok_calls,
        "opportunities": opps,
        "answered": ans,
        "abstained": total_bucket["abstained"],
        "correct": corr,
        "wrong": wrong,
        "false_approvals": total_bucket["false_approvals"],
        "false_deductions": total_bucket["false_deductions"],
        "spurious_not_applicable": total_bucket["spurious_not_applicable"],
        "coverage": round(ans / opps, 4) if opps > 0 else 0.0,
        "wrong_per_100": round((wrong / opps) * 100.0, 2) if opps > 0 else 0.0,
        "correct_per_100": round((corr / opps) * 100.0, 2) if opps > 0 else 0.0,
        "closure_and_control": {
            "opportunities": cc_opps,
            "wrong_per_100": round((closure_control_bucket["wrong"] / cc_opps) * 100.0, 2)
            if cc_opps > 0
            else 0.0,
            "correct_per_100": round((closure_control_bucket["correct"] / cc_opps) * 100.0, 2)
            if cc_opps > 0
            else 0.0,
            "coverage": round(closure_control_bucket["answered"] / cc_opps, 4)
            if cc_opps > 0
            else None,
        },
        "overall_confusion_matrix": overall_cm,
        "by_criterion": by_criterion,
        "subgroups": subgroups_summary,
        "verified_quote_rate": round(verified_quotes / total_quotes, 4)
        if total_quotes > 0
        else None,
        "right_role_rate": round(right_role_quotes / total_quotes, 4) if total_quotes > 0 else None,
        "surviving_fabricated_quotes_total": fabricated_quotes,
        "misattributed_agents_total": misattributed_agents,
        "policy_violations_total": policy_violations,
        "critical_case_failures": critical_case_failures,
        "cost_usd_total": round(total_cost, 6),
        "cost_usd_mean": round(total_cost / len(cases), 6) if cases else 0.0,
        "p95_latency_s": round(p95, 4) if p95 is not None else None,
        "llm_calls_total": total_llm_calls,
        "llm_calls_per_call": round(total_llm_calls / len(cases), 4) if cases else 0.0,
        "per_call_metrics": per_call_metrics,
    }


def _paired_error_reduction_ci(
    paired_base_cand: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    if len(paired_base_cand) < 2:
        return None
    rng = random.Random(seed)
    n = len(paired_base_cand)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        draw = [paired_base_cand[rng.randrange(n)] for _ in range(n)]
        b_opps = sum(int(b["opportunities"]) for b, _ in draw)
        c_opps = sum(int(c["opportunities"]) for _, c in draw)
        if b_opps == 0 or c_opps == 0:
            continue
        b_err = (sum(int(b["wrong"]) for b, _ in draw) / b_opps) * 100.0
        c_err = (sum(int(c["wrong"]) for _, c in draw) / c_opps) * 100.0
        diffs.append(b_err - c_err)
    if not diffs:
        return None
    diffs.sort()
    lo = max(0, int(0.025 * len(diffs)))
    hi = min(len(diffs) - 1, int(0.975 * len(diffs)))
    return round(diffs[lo], 4), round(diffs[hi], 4)


def compare_coaching_runs(
    cases: Sequence[CoachingEvalCase],
    baseline_outputs: Sequence[CoachingCaseRunOutput],
    candidate_outputs: Sequence[CoachingCaseRunOutput],
    *,
    audio_baseline_outputs: Sequence[CoachingCaseRunOutput] | None = None,
    audio_candidate_outputs: Sequence[CoachingCaseRunOutput] | None = None,
    coach_ratings: Sequence[CoachRating] = (),
    adjudications: Sequence[AdjudicationRecord] = (),
    blind_votes: Sequence[BlindRecommendationVote] = (),
    max_coverage_drop: float = 0.02,
    max_latency_ratio: float = 1.25,
    baseline_budget_usd: float | None = None,
    min_paired_calls: int = 10,
    min_opportunities: int = 20,
    min_subgroup_opportunities: int = 5,
    max_subgroup_regression_pp: float = 5.0,
    require_locked_human_test: bool = True,
    require_blind_preferences: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare baseline vs candidate on frozen transcript (+ separate audio stage) & gate.

    Fas 01 (red-team plan): the activation set is validated *before* indexing.
    Duplicate (call_id, stage) outputs, outputs for unknown calls, foreign or
    repeated blind votes, and — for locked evaluation — any case outside the
    test split are hard evidence violations, never silently absorbed.
    """
    structure_reasons: list[str] = []

    def _index_outputs(
        outputs: Sequence[CoachingCaseRunOutput], stage: str, label: str
    ) -> dict[str, CoachingCaseRunOutput]:
        out: dict[str, CoachingCaseRunOutput] = {}
        for o in outputs:
            if o.stage != stage:
                continue
            if o.call_id in out:
                structure_reasons.append(f"duplicate_output:{label}:{o.call_id}")
                continue
            out[o.call_id] = o
        return out

    known_ids = {c.call_id for c in cases}
    base_map = _index_outputs(baseline_outputs, "frozen_transcript", "baseline")
    cand_map = _index_outputs(candidate_outputs, "frozen_transcript", "candidate")
    for label, mapping in (("baseline", base_map), ("candidate", cand_map)):
        unknown = sorted(set(mapping) - known_ids)
        if unknown:
            structure_reasons.append(f"unknown_output_calls:{label}:{','.join(unknown[:3])}")

    eval_cases = list(cases)
    if require_locked_human_test:
        non_test = [c.call_id for c in cases if c.split != "test"]
        if non_test:
            structure_reasons.append("non_test_cases_in_locked_eval")
        eval_cases = [c for c in cases if c.split == "test"]
        if not eval_cases:
            structure_reasons.append("no_test_cases")
    paired_cases = [c for c in eval_cases if c.call_id in base_map and c.call_id in cand_map]

    base_summary = evaluate_coaching_run(
        paired_cases,
        base_map,
        run_id="baseline_frozen",
        stage="frozen_transcript",
    )
    cand_summary = evaluate_coaching_run(
        paired_cases,
        cand_map,
        run_id="candidate_frozen",
        stage="frozen_transcript",
    )

    safety_failures: list[str] = []
    quality_reasons: list[str] = []

    quality_reasons.extend(dict.fromkeys(structure_reasons))
    if len(paired_cases) != len(eval_cases):
        quality_reasons.append("unpaired_calls")

    for c in paired_cases:
        bo = base_map[c.call_id]
        co = cand_map[c.call_id]
        if (
            bo.transcript_version != c.transcript_version
            or co.transcript_version != c.transcript_version
            or bo.role_map_version != c.role_map_version
            or co.role_map_version != c.role_map_version
        ):
            quality_reasons.append("transcript_or_role_version_mismatch")
            break

    # Technical safety checks (separate from quality proof)
    base_calls_by_id = {m["call_id"]: m for m in base_summary["per_call_metrics"]}
    cand_calls_by_id = {m["call_id"]: m for m in cand_summary["per_call_metrics"]}
    fixed_critical_regressions = sum(
        1
        for cid, cm in cand_calls_by_id.items()
        if cm["critical_case"]
        and cid in base_calls_by_id
        and (
            int(cm["wrong"]) > int(base_calls_by_id[cid]["wrong"])
            or (not cm["ok"] and base_calls_by_id[cid]["ok"])
        )
    )
    if fixed_critical_regressions > 0:
        safety_failures.append(f"fixed_critical_regressions:{fixed_critical_regressions}")
    if cand_summary["misattributed_agents_total"] > 0:
        safety_failures.append(f"misattributed_agents:{cand_summary['misattributed_agents_total']}")
    if cand_summary["surviving_fabricated_quotes_total"] > 0:
        safety_failures.append(
            f"surviving_fabricated_quotes:{cand_summary['surviving_fabricated_quotes_total']}"
        )
    if cand_summary["policy_violations_total"] > 0:
        safety_failures.append(f"policy_regressions:{cand_summary['policy_violations_total']}")

    # Stage 2 separate audio end-to-end evaluation
    audio_comparison: dict[str, Any] | None = None
    if audio_baseline_outputs is not None and audio_candidate_outputs is not None:
        ab_map = _index_outputs(audio_baseline_outputs, "audio_end_to_end", "audio_baseline")
        ac_map = _index_outputs(audio_candidate_outputs, "audio_end_to_end", "audio_candidate")
        quality_reasons.extend(dict.fromkeys(structure_reasons))
        audio_cases = [c for c in eval_cases if c.call_id in ab_map and c.call_id in ac_map]
        if len(audio_cases) != len(eval_cases):
            quality_reasons.append("unpaired_audio_calls")
        ab_sum = evaluate_coaching_run(
            audio_cases, ab_map, run_id="baseline_audio", stage="audio_end_to_end"
        )
        ac_sum = evaluate_coaching_run(
            audio_cases, ac_map, run_id="candidate_audio", stage="audio_end_to_end"
        )
        if ac_sum["misattributed_agents_total"] > 0:
            safety_failures.append(
                f"audio_misattributed_agents:{ac_sum['misattributed_agents_total']}"
            )
        if ac_sum["surviving_fabricated_quotes_total"] > 0:
            safety_failures.append(
                f"audio_surviving_fabricated_quotes:{ac_sum['surviving_fabricated_quotes_total']}"
            )
        if ac_sum["policy_violations_total"] > 0:
            safety_failures.append(f"audio_policy_regressions:{ac_sum['policy_violations_total']}")
        audio_comparison = {
            "paired_calls": len(audio_cases),
            "baseline": ab_sum,
            "candidate": ac_sum,
            "wrong_per_100_delta": round(ac_sum["wrong_per_100"] - ab_sum["wrong_per_100"], 4),
            "correct_per_100_delta": round(
                ac_sum["correct_per_100"] - ab_sum["correct_per_100"], 4
            ),
            "coverage_delta": round(ac_sum["coverage"] - ab_sum["coverage"], 4),
        }

    hygiene_violations = validate_split_hygiene(
        cases,
        target_split="test" if require_locked_human_test else "all",
    )
    if require_locked_human_test:
        quality_reasons.extend(hygiene_violations)

    paired_call_tuples = [
        (base_calls_by_id[c.call_id], cand_calls_by_id[c.call_id]) for c in paired_cases
    ]
    ci_95 = _paired_error_reduction_ci(paired_call_tuples, n_bootstrap=n_bootstrap, seed=seed)
    error_reduction = round(base_summary["wrong_per_100"] - cand_summary["wrong_per_100"], 4)
    correct_delta = round(cand_summary["correct_per_100"] - base_summary["correct_per_100"], 4)
    coverage_delta = round(cand_summary["coverage"] - base_summary["coverage"], 4)

    latency_ratio: float | None = None
    if (
        cand_summary["p95_latency_s"] is not None
        and base_summary["p95_latency_s"] is not None
        and base_summary["p95_latency_s"] > 0
    ):
        latency_ratio = round(cand_summary["p95_latency_s"] / base_summary["p95_latency_s"], 4)

    degraded_subgroups: list[str] = []
    for sk, b_sub in base_summary["subgroups"].items():
        c_sub = cand_summary["subgroups"].get(sk)
        if (
            c_sub is None
            or b_sub["opportunities"] < min_subgroup_opportunities
            or c_sub["opportunities"] < min_subgroup_opportunities
        ):
            continue
        if (
            c_sub["wrong_per_100"] - b_sub["wrong_per_100"] > max_subgroup_regression_pp
            or c_sub["correct_per_100"] - b_sub["correct_per_100"] < -max_subgroup_regression_pp
        ):
            degraded_subgroups.append(sk)

    calibration = compute_coach_agreement(coach_ratings, adjudications) if coach_ratings else None
    # Fas 01 / A2: blind votes must belong to the evaluated test calls, and a
    # coach may vote only once per call. Foreign/repeated votes invalidate
    # the blind evidence instead of being silently counted.
    paired_ids = {c.call_id for c in paired_cases}
    trustable_votes: list[BlindRecommendationVote] = []
    seen_coach_call: set[tuple[str, str]] = set()
    blind_invalid = False
    for vote in blind_votes:
        if vote.call_id not in paired_ids:
            blind_invalid = True
            continue
        key = (vote.coach_id, vote.call_id)
        if key in seen_coach_call:
            blind_invalid = True
            continue
        seen_coach_call.add(key)
        trustable_votes.append(vote)
    if blind_invalid:
        quality_reasons.append("invalid_blind_votes")
    blind_prefs = (
        evaluate_blind_preferences(
            trustable_votes, n_bootstrap=n_bootstrap, seed=seed, min_pairs=min_paired_calls
        )
        if trustable_votes
        else None
    )

    sample_too_small = (
        len(paired_cases) < min_paired_calls
        or cand_summary["opportunities"] < min_opportunities
        or base_summary["opportunities"] < min_opportunities
    )

    if sample_too_small:
        quality_reasons.append("insufficient_evidence")

    if ci_95 is None or ci_95[0] <= 0.0:
        quality_reasons.append("bootstrap_ci_includes_zero")
    if correct_delta <= 0.0:
        quality_reasons.append("no_increase_in_correct_per_100")
    if coverage_delta < -max_coverage_drop - 1e-9:
        quality_reasons.append(f"coverage_drop_exceeded:{coverage_delta:.4f}")
    if degraded_subgroups:
        quality_reasons.append(f"degraded_subgroups:{','.join(degraded_subgroups)}")
    if latency_ratio is None or latency_ratio > max_latency_ratio + 1e-9:
        quality_reasons.append(
            f"p95_latency_exceeded:{latency_ratio}"
            if latency_ratio is not None
            else "missing_p95_latency"
        )
    budget_limit = (
        baseline_budget_usd if baseline_budget_usd is not None else base_summary["cost_usd_total"]
    )
    if cand_summary["cost_usd_total"] > budget_limit + 1e-9:
        quality_reasons.append("budget_exceeded")

    if blind_prefs is not None and not blind_prefs["statistically_supported"]:
        quality_reasons.append("blind_preference_not_supported")
    elif require_blind_preferences and blind_prefs is None:
        quality_reasons.append("missing_blind_preferences")

    dedup_reasons = list(dict.fromkeys(quality_reasons))
    technical_safety_status: Literal["passed", "failed"] = (
        "passed" if not safety_failures else "failed"
    )

    if hygiene_violations and require_locked_human_test:
        quality_evidence_status: Literal["accepted", "rejected", "insufficient_evidence"] = (
            "rejected"
        )
    elif sample_too_small:
        quality_evidence_status = "insufficient_evidence"
    elif not dedup_reasons:
        quality_evidence_status = "accepted"
    else:
        quality_evidence_status = "rejected"

    base_err_rate = min(
        0.99,
        max(
            0.01,
            base_summary["wrong"] / base_summary["opportunities"]
            if base_summary["opportunities"] > 0
            else 0.25,
        ),
    )
    recommended_sample_size = required_sample_size_for_error_rate(
        base_err_rate,
        min(base_err_rate, 0.05),
    )

    overall_accepted = technical_safety_status == "passed" and quality_evidence_status == "accepted"

    return {
        "schema": "coaching_eval_comparison_v1",
        "timestamp": datetime.now(UTC).isoformat(),
        "technical_safety_status": technical_safety_status,
        "technical_safety_failures": safety_failures,
        "quality_evidence_status": quality_evidence_status,
        "accepted": overall_accepted,
        "rejection_reasons": dedup_reasons,
        "insufficient_label": "otillräckligt underlag"
        if quality_evidence_status == "insufficient_evidence"
        else None,
        "technical_safety_vs_quality_note": TECHNICAL_SAFETY_VS_QUALITY_NOTE,
        "paired_calls": len(paired_cases),
        "hygiene_violations": hygiene_violations,
        "frozen_transcript_baseline": base_summary,
        "frozen_transcript_candidate": cand_summary,
        "audio_end_to_end": audio_comparison,
        "error_reduction_per_100": error_reduction,
        "error_reduction_ci_95": list(ci_95) if ci_95 is not None else None,
        "correct_per_100_delta": correct_delta,
        "coverage_delta": coverage_delta,
        "p95_latency_ratio": latency_ratio,
        "budget_limit_usd": round(budget_limit, 6),
        "candidate_cost_usd_total": cand_summary["cost_usd_total"],
        "degraded_subgroups": degraded_subgroups,
        "recommended_sample_size_per_arm": recommended_sample_size,
        "calibration_agreement": calibration,
        "blind_preferences": blind_prefs,
    }


def save_coaching_eval_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Persist privacy-safe comparison report JSON to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


__all__ = [
    "AdjudicationRecord",
    "BLIND_DIMENSIONS",
    "BlindDimension",
    "BlindRecommendationVote",
    "CoachRating",
    "CoachingCaseRunOutput",
    "CoachingEvalCase",
    "DECISION_STATES",
    "DecisionState",
    "StratificationTags",
    "TECHNICAL_SAFETY_VS_QUALITY_NOTE",
    "build_blind_preference_packet",
    "compare_coaching_runs",
    "compute_coach_agreement",
    "evaluate_blind_preferences",
    "evaluate_coaching_run",
    "required_sample_size_for_error_rate",
    "save_coaching_eval_report",
    "validate_split_hygiene",
]
