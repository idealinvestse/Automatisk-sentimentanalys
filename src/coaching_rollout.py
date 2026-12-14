"""Separate rollout flag, offline shadow runner, and safe rollback for coaching_v2 (PR 10).

`UserConfig.coaching_v2` is completely decoupled from `UserConfig.diarization`
and defaults to `mode="off"`. Activation requires both an explicitly approved
profile name and a non-empty `decision_record_ref`. Shadow mode runs local
deterministic v2 evaluation with zero external LLM calls, zero emitted alerts,
and zero mutations to operator reports or employee metrics.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .install.config_schema import CoachingV2RolloutConfig

RolloutMode = Literal["off", "shadow", "active"]

_BLOCKED_TEXT_KEYS = frozenset(
    {
        "text",
        "quote",
        "transcript",
        "segments",
        "evidence_spans",
        "evidence_refs",
        "rationale",
        "observation",
        "alternative",
        "exercise",
        "reason",
    }
)


class CoachingV2RuntimeDecision(BaseModel):
    """Frozen per-run rollout decision resolved before analysis executes."""

    model_config = ConfigDict(extra="forbid")

    mode: RolloutMode
    profile: str
    effective_profile: str
    effective_qa_scorecard: str | None = None
    v2_active: bool = False
    run_shadow: bool = False
    decision_reason: str
    decision_record_ref: str = ""


def is_kill_switch_active() -> bool:
    """True when `SENTIMENT_COACHING_V2_KILL_SWITCH` forces emergency shutdown."""
    return os.getenv("SENTIMENT_COACHING_V2_KILL_SWITCH", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _parse_profile_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def resolve_coaching_v2_config(
    explicit: CoachingV2RolloutConfig | None = None,
) -> CoachingV2RolloutConfig:
    """Resolve coaching_v2 rollout config from explicit override, UserConfig, and env."""
    if explicit is not None:
        cfg = explicit.model_copy(deep=True)
    else:
        data: dict[str, Any] = CoachingV2RolloutConfig().model_dump()
        try:
            from .install.user_config import load_user_config

            uc = load_user_config()
            cv2 = getattr(uc, "coaching_v2", None)
            if cv2 is not None:
                data.update(cv2.model_dump())
        except Exception:
            pass

        env_mode = os.getenv("SENTIMENT_COACHING_V2_MODE")
        if env_mode is not None and env_mode.strip():
            data["mode"] = env_mode.strip().lower()

        if "SENTIMENT_COACHING_V2_APPROVED_PROFILES" in os.environ:
            data["approved_profiles"] = _parse_profile_csv(
                os.environ.get("SENTIMENT_COACHING_V2_APPROVED_PROFILES")
            )

        env_ref = os.getenv("SENTIMENT_COACHING_V2_DECISION_REF")
        if env_ref is not None:
            data["decision_record_ref"] = env_ref.strip()

        env_dir = os.getenv("SENTIMENT_COACHING_V2_SHADOW_DIR")
        if env_dir is not None and env_dir.strip():
            data["store_dir"] = env_dir.strip()

        cfg = CoachingV2RolloutConfig.model_validate(data)

    if is_kill_switch_active():
        cfg = cfg.model_copy(update={"mode": "off"})
    return cfg


def resolve_coaching_v2_decision(
    config: CoachingV2RolloutConfig,
    *,
    profile: str,
    explicit_v2_profile: bool = False,
) -> CoachingV2RuntimeDecision:
    """Resolve whether coaching_support_v2 is active, shadowed, or off (fail-closed)."""
    norm_profile = (profile or "default").strip().lower() or "default"
    if is_kill_switch_active():
        fallback_profile = "callcenter" if explicit_v2_profile else norm_profile
        return CoachingV2RuntimeDecision(
            mode="off",
            profile=norm_profile,
            effective_profile=fallback_profile,
            effective_qa_scorecard="standard_support_v1" if explicit_v2_profile else None,
            v2_active=False,
            run_shadow=False,
            decision_reason="kill_switch_active",
            decision_record_ref=config.decision_record_ref.strip(),
        )

    if explicit_v2_profile:
        # Fas 02 / A5: an explicit profile choice is NOT a publication
        # exemption. It follows the same gate as the ordinary path: off ->
        # off, shadow -> shadow observation, active -> approved + decision
        # record required. (Previously explicit choice activated v2 even
        # with mode="off".)
        if config.mode == "active":
            approved = {p.strip().lower() for p in config.approved_profiles if p.strip()}
            ref = config.decision_record_ref.strip()
            if "coaching_support_v2" in approved and bool(ref):
                return CoachingV2RuntimeDecision(
                    mode="active",
                    profile=norm_profile,
                    effective_profile="coaching_support_v2",
                    effective_qa_scorecard="coaching_support_v2",
                    v2_active=True,
                    run_shadow=False,
                    decision_reason="explicit_opt_in_approved",
                    decision_record_ref=ref,
                )
            return CoachingV2RuntimeDecision(
                mode="active",
                profile=norm_profile,
                effective_profile="callcenter",
                effective_qa_scorecard="standard_support_v1",
                v2_active=False,
                run_shadow=False,
                decision_reason="explicit_opt_in_unapproved",
                decision_record_ref=ref,
            )
        if config.mode == "shadow":
            return CoachingV2RuntimeDecision(
                mode="shadow",
                profile=norm_profile,
                effective_profile=norm_profile,
                effective_qa_scorecard=None,
                v2_active=False,
                run_shadow=True,
                decision_reason="explicit_opt_in_shadow",
                decision_record_ref=config.decision_record_ref.strip(),
            )
        return CoachingV2RuntimeDecision(
            mode="off",
            profile=norm_profile,
            effective_profile="callcenter",
            effective_qa_scorecard="standard_support_v1",
            v2_active=False,
            run_shadow=False,
            decision_reason="explicit_opt_in_rollout_off",
            decision_record_ref=config.decision_record_ref.strip(),
        )

    if config.mode == "active":
        approved = {p.strip().lower() for p in config.approved_profiles if p.strip()}
        ref = config.decision_record_ref.strip()
        if norm_profile in approved and bool(ref):
            return CoachingV2RuntimeDecision(
                mode="active",
                profile=norm_profile,
                effective_profile="coaching_support_v2",
                effective_qa_scorecard="coaching_support_v2",
                v2_active=True,
                run_shadow=False,
                decision_reason="rollout_active_approved",
                decision_record_ref=ref,
            )
        return CoachingV2RuntimeDecision(
            mode="active",
            profile=norm_profile,
            effective_profile=norm_profile,
            effective_qa_scorecard=None,
            v2_active=False,
            run_shadow=False,
            decision_reason="active_unapproved_profile_or_missing_decision_record",
            decision_record_ref=ref,
        )

    if config.mode == "shadow":
        return CoachingV2RuntimeDecision(
            mode="shadow",
            profile=norm_profile,
            effective_profile=norm_profile,
            effective_qa_scorecard=None,
            v2_active=False,
            run_shadow=True,
            decision_reason="shadow_observation",
            decision_record_ref=config.decision_record_ref.strip(),
        )

    return CoachingV2RuntimeDecision(
        mode="off",
        profile=norm_profile,
        effective_profile=norm_profile,
        effective_qa_scorecard=None,
        v2_active=False,
        run_shadow=False,
        decision_reason="rollout_off",
        decision_record_ref=config.decision_record_ref.strip(),
    )


def _strip_text_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_text_fields(v)
            for k, v in obj.items()
            if str(k).lower() not in _BLOCKED_TEXT_KEYS
        }
    if isinstance(obj, list):
        return [_strip_text_fields(v) for v in obj]
    return obj


def _resolved_api_state_dir() -> Path:
    from .api.settings import get_api_settings

    env_state = (os.getenv("API_STATE_DIR") or "").strip()
    if env_state:
        return Path(env_state)
    return Path(get_api_settings().state_dir)


class CoachingShadowDiffStore:
    """Privacy-safe local store for coaching_v2 shadow comparisons."""

    def __init__(
        self,
        store_dir: str | Path | None = None,
        *,
        state_dir: str | Path | None = None,
    ) -> None:
        base_state = Path(state_dir) if state_dir else _resolved_api_state_dir()
        calls_dir = (base_state / "calls").resolve()

        raw_explicit = str(store_dir).strip() if store_dir is not None else ""
        if not raw_explicit and state_dir is None:
            raw_explicit = (os.getenv("SENTIMENT_COACHING_V2_SHADOW_DIR") or "").strip()

        target = Path(raw_explicit) if raw_explicit else (base_state / "coaching_v2_shadow")
        if target.name == "calls" or target.resolve() == calls_dir:
            raise ValueError("CoachingShadowDiffStore must stay isolated from CallStore 'calls'")

        self._root = target
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def root_dir(self) -> Path:
        return self._root

    def save(self, record: dict[str, Any]) -> Path:
        rec_id = str(record.get("record_id") or uuid.uuid4().hex)
        safe_id = "".join(ch for ch in rec_id if ch.isalnum() or ch in {".", "_", "-"})[:128]
        if not safe_id:
            safe_id = uuid.uuid4().hex
        sanitized = _strip_text_fields(dict(record))
        sanitized["record_id"] = safe_id
        sanitized.setdefault("schema", "coaching_v2_shadow_diff_v1")
        sanitized.setdefault("created_at", datetime.now(UTC).isoformat())

        path = self._root / f"{safe_id}.json"
        with self._lock:
            path.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        items: list[tuple[float, dict[str, Any]]] = []
        with self._lock:
            for path in self._root.glob("*.json"):
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        items.append((path.stat().st_mtime, loaded))
                except (OSError, json.JSONDecodeError):
                    continue
        items.sort(key=lambda pair: pair[0], reverse=True)
        return [row for _, row in items[:limit]]


def _extract_shadow_summary(results: dict[str, Any]) -> dict[str, Any]:
    qa = results.get("qa") or results.get("compliance_qa") or {}
    qa_dict = qa if isinstance(qa, dict) else {}
    clos = results.get("call_closure")
    clos_dict = clos if isinstance(clos, dict) else {}
    ctrl = results.get("conversation_control")
    ctrl_dict = ctrl if isinstance(ctrl, dict) else {}
    telem = results.get("llm_telemetry")
    telem_dict = telem if isinstance(telem, dict) else {}
    return {
        "qa_status": qa_dict.get("status"),
        "qa_score": qa_dict.get("overall_qa_score"),
        "qa_coverage": qa_dict.get("coverage"),
        "critical_status": qa_dict.get("critical_status"),
        "closure_status": clos_dict.get("closure_status") or qa_dict.get("closure_status"),
        "resolution_status": clos_dict.get("resolution_status") or qa_dict.get("resolution_status"),
        "control_status": ctrl_dict.get("status"),
        "llm_calls": int(telem_dict.get("llm_calls") or 0),
    }


def run_coaching_v2_shadow_comparison(
    *,
    segments: Sequence[Any],
    primary_report: Any,
    decision: CoachingV2RuntimeDecision,
    device: str = "cpu",
    store: CoachingShadowDiffStore,
    call_ref: str | None = None,
) -> dict[str, Any]:
    """Run local deterministic v2 shadow analysis without alerts, LLM calls, or CallStore writes."""
    from .pipeline import CallAnalysisPipeline

    primary_results = getattr(primary_report, "results", None)
    primary_summary = _extract_shadow_summary(
        primary_results if isinstance(primary_results, dict) else {}
    )

    seg_dicts = [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in segments]
    t0 = time.perf_counter()
    cand_ok = False
    cand_error: str | None = None
    cand_summary: dict[str, Any] = {}

    try:
        shadow_pipe = CallAnalysisPipeline(
            device=device,
            profile="coaching_support_v2",
            asr_provider="local",
            cloud_fallback_local=False,
            use_mistral_llm=False,
            deep_analysis=False,
            qa_scorecard="coaching_support_v2",
            coaching_v2_config=CoachingV2RolloutConfig(mode="off"),
        )
        shadow_pipe.llm_blocked = True
        shadow_pipe._coaching_v2_shadow_disabled = True
        shadow_report = shadow_pipe.analyze_segments(seg_dicts)
        shadow_res = shadow_report.results if isinstance(shadow_report.results, dict) else {}
        cand_summary = _extract_shadow_summary(shadow_res)
        cand_summary["llm_calls"] = 0
        cand_ok = True
    except Exception as exc:
        cand_ok = False
        cand_error = type(exc).__name__

    latency_s = round(time.perf_counter() - t0, 4)
    p_score = primary_summary.get("qa_score")
    c_score = cand_summary.get("qa_score") if cand_summary else None
    record = {
        "schema": "coaching_v2_shadow_diff_v1",
        "record_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "call_ref": call_ref or "anonymous_shadow_call",
        "mode": decision.mode,
        "primary_profile": decision.profile,
        "candidate_profile": "coaching_support_v2",
        "candidate_ok": cand_ok,
        "candidate_error": cand_error,
        "candidate_latency_s": latency_s,
        "llm_calls": 0,
        "alerts_emitted": 0,
        "primary_metrics": primary_summary,
        "candidate_metrics": cand_summary or None,
        "delta": {
            "qa_score": (
                round(float(c_score) - float(p_score), 2)
                if isinstance(p_score, int | float) and isinstance(c_score, int | float)
                else None
            ),
            "qa_status_changed": primary_summary.get("qa_status") != cand_summary.get("qa_status")
            if cand_summary
            else None,
        },
    }
    store.save(record)
    return record


class CoachingRollbackStatus(BaseModel):
    """Persisted marker written atomically on emergency rollback."""

    model_config = ConfigDict(extra="forbid")

    active: bool = True
    reason: str
    invalidated_by: str
    invalidated_at: str
    affected_calls: list[str] = Field(default_factory=list)
    invalidated_assessment_ids: list[str] = Field(default_factory=list)

    @field_validator("reason", "invalidated_by")
    @classmethod
    def _clean(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Rollback marker field must not be empty")
        return cleaned


def execute_coaching_v2_rollback(
    call_store: Any,
    *,
    state_dir: str | Path,
    reason: str,
    invalidated_by: str = "operator",
    target_call_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Invalidate coaching_support_v2 assessments and persist rollback marker across restarts."""
    inv_result = call_store.invalidate_assessments(
        reason=reason,
        invalidated_by=invalidated_by,
        assessment_method_versions=("qa_coaching_support_v2",),
        target_call_ids=target_call_ids,
    )
    marker = CoachingRollbackStatus(
        active=True,
        reason=reason,
        invalidated_by=invalidated_by,
        invalidated_at=datetime.now(UTC).isoformat(),
        affected_calls=list(inv_result.get("affected_calls") or []),
        invalidated_assessment_ids=list(inv_result.get("invalidated_assessment_ids") or []),
    )
    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    marker_path = root / "coaching_v2_rollback.json"
    tmp_path = root / "coaching_v2_rollback.json.tmp"
    tmp_path.write_text(
        json.dumps(marker.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(marker_path)
    return marker.model_dump(mode="json")


__all__ = [
    "CoachingRollbackStatus",
    "CoachingShadowDiffStore",
    "CoachingV2RolloutConfig",
    "CoachingV2RuntimeDecision",
    "RolloutMode",
    "execute_coaching_v2_rollback",
    "is_kill_switch_active",
    "resolve_coaching_v2_config",
    "resolve_coaching_v2_decision",
    "run_coaching_v2_shadow_comparison",
]
