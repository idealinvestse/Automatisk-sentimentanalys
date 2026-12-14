"""Local shadow diarization, feature-flag rollout/rollback, and privacy-safe diff store (P6)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import time
import uuid
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator

from .core.word_turns import build_word_turns

logger = logging.getLogger(__name__)

AudioType = Literal["mono", "stereo", "unknown"]
RolloutMode = Literal["off", "shadow", "active"]

LOCAL_DIARIZATION_BACKENDS = frozenset({"heuristic", "sherpa_onnx", "pyannote"})
_ALLOWED_APPROVED_TYPES = frozenset({"mono", "stereo"})


def _normalize_diarization_backend(value: str | None) -> str:
    if not value:
        return "heuristic"
    return str(value).strip().lower().replace("-", "_")


class ShadowDiarizationConfig(BaseModel):
    """Fail-closed policy for local shadow diarization and gated rollout."""

    mode: RolloutMode = "off"
    primary_backend: str = "heuristic"
    candidate_backend: str = "sherpa_onnx"
    candidate_num_speakers: int | None = 2
    approved_audio_types: list[Literal["mono", "stereo"]] = Field(default_factory=list)
    shadow_all_audio_types: bool = True
    store_dir: str = ""

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> str:
        raw = str(value or "off").strip().lower()
        if raw not in {"off", "shadow", "active"}:
            raise ValueError(
                f"Unsupported diarization rollout mode '{value}'. Use off|shadow|active"
            )
        return raw

    @field_validator("primary_backend", "candidate_backend", mode="before")
    @classmethod
    def _validate_local_backend(cls, value: Any) -> str:
        norm = _normalize_diarization_backend(str(value) if value is not None else "")
        if norm not in LOCAL_DIARIZATION_BACKENDS:
            raise ValueError(
                f"Diarization backend '{value}' is not an approved local backend "
                f"{sorted(LOCAL_DIARIZATION_BACKENDS)}. Automatic cloud switching is forbidden."
            )
        return norm

    @field_validator("candidate_num_speakers", mode="before")
    @classmethod
    def _parse_num_speakers(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, str):
            tok = value.strip().lower()
            if tok in {"", "auto", "none", "null"}:
                return None
            return int(tok)
        parsed = int(value)
        if parsed < 1:
            raise ValueError("candidate_num_speakers must be >= 1 or None")
        return parsed

    @field_validator("approved_audio_types", mode="before")
    @classmethod
    def _parse_approved_types(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = [part.strip().lower() for part in value.split(",") if part.strip()]
        elif isinstance(value, list | tuple | set):
            items = [str(part).strip().lower() for part in value if str(part).strip()]
        else:
            raise ValueError("approved_audio_types must be a list or comma-separated string")

        cleaned: list[str] = []
        for item in items:
            if item not in _ALLOWED_APPROVED_TYPES:
                raise ValueError(
                    f"Invalid approved_audio_type '{item}'. Expected one of {sorted(_ALLOWED_APPROVED_TYPES)}"
                )
            if item not in cleaned:
                cleaned.append(item)
        return cleaned


class DiarizationRuntimeDecision(BaseModel):
    """Frozen per-job diarization decision captured before transcription starts."""

    mode: RolloutMode
    audio_type: AudioType
    channels: int | None = None
    sample_rate: int | None = None
    duration_s: float | None = None
    effective_backend: str
    effective_num_speakers: int | None = None
    primary_backend: str
    candidate_backend: str
    candidate_num_speakers: int | None = None
    run_shadow: bool = False
    activated: bool = False
    decision_reason: str
    primary_fingerprint: str
    candidate_fingerprint: str


def resolve_shadow_config(
    explicit: ShadowDiarizationConfig | None = None,
) -> ShadowDiarizationConfig:
    """Resolve P6 rollout configuration from explicit override, UserConfig, and env."""
    if explicit is not None:
        return explicit.model_copy(deep=True)

    data: dict[str, Any] = ShadowDiarizationConfig().model_dump()
    try:
        from .install.user_config import load_user_config

        cfg = load_user_config()
        diar_cfg = getattr(cfg, "diarization", None)
        if diar_cfg is not None:
            data.update(diar_cfg.model_dump())
    except Exception as exc:
        logger.debug(
            "Using default P6 diarization rollout config (user_config unavailable): %s", exc
        )

    env_mode = os.getenv("SENTIMENT_DIARIZATION_MODE")
    if env_mode is not None and env_mode.strip():
        data["mode"] = env_mode.strip()

    env_primary = os.getenv("SENTIMENT_DIARIZATION_PRIMARY")
    if env_primary is not None and env_primary.strip():
        data["primary_backend"] = env_primary.strip()

    env_candidate = os.getenv("SENTIMENT_DIARIZATION_CANDIDATE")
    if env_candidate is not None and env_candidate.strip():
        data["candidate_backend"] = env_candidate.strip()

    if "SENTIMENT_DIARIZATION_CANDIDATE_SPEAKERS" in os.environ:
        data["candidate_num_speakers"] = os.environ["SENTIMENT_DIARIZATION_CANDIDATE_SPEAKERS"]

    if "SENTIMENT_DIARIZATION_APPROVED_TYPES" in os.environ:
        data["approved_audio_types"] = os.environ["SENTIMENT_DIARIZATION_APPROVED_TYPES"]

    env_store = os.getenv("SENTIMENT_DIARIZATION_SHADOW_DIR")
    if env_store is not None and env_store.strip():
        data["store_dir"] = env_store.strip()

    return ShadowDiarizationConfig.model_validate(data)


def inspect_audio_type(audio_path: str) -> dict[str, Any]:
    """Inspect local audio channel layout without altering the recording."""
    info: dict[str, Any] = {
        "audio_type": "unknown",
        "channels": None,
        "sample_rate": None,
        "duration_s": None,
    }
    try:
        with wave.open(audio_path, "rb") as wf:
            channels = int(wf.getnchannels())
            rate = int(wf.getframerate())
            frames = int(wf.getnframes())
            info["channels"] = channels
            info["sample_rate"] = rate
            info["duration_s"] = round(frames / rate, 3) if rate > 0 else None
            if channels == 1:
                info["audio_type"] = "mono"
            elif channels == 2:
                info["audio_type"] = "stereo"
            return info
    except Exception:
        pass

    try:
        import soundfile as sf  # type: ignore

        meta = sf.info(audio_path)
        channels = int(meta.channels)
        rate = int(meta.samplerate)
        info["channels"] = channels
        info["sample_rate"] = rate
        info["duration_s"] = round(float(meta.duration), 3) if meta.duration else None
        if channels == 1:
            info["audio_type"] = "mono"
        elif channels == 2:
            info["audio_type"] = "stereo"
    except Exception:
        pass
    return info


def _sherpa_asset_digests(manifest_file: Path | None = None) -> dict[str, str] | str:
    """Read local Sherpa-ONNX checksum digests from manifest.json when available."""
    try:
        if manifest_file is None:
            from .install.diarization_assets import default_diarization_cache_dir

            manifest_file = default_diarization_cache_dir() / "manifest.json"
        if not manifest_file.is_file():
            return "unverified"
        loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
        artifacts = loaded.get("artifacts") if isinstance(loaded, dict) else None
        if not isinstance(artifacts, dict) or not artifacts:
            return "unverified"
        digests: dict[str, str] = {}
        for role_key, art in sorted(artifacts.items()):
            if isinstance(art, dict):
                digest = art.get("extracted_sha256") or art.get("sha256") or "none"
                digests[str(role_key)] = str(digest)
        return digests or "unverified"
    except Exception:
        return "unverified"


def compute_diarization_fingerprint(
    *,
    backend: str,
    num_speakers: int | None,
    asr_backend: str,
    asr_model: str,
    audio_type: str,
    manifest_file: Path | None = None,
) -> str:
    """Compute reproducible model + configuration fingerprint for diarization runs."""
    norm_backend = _normalize_diarization_backend(backend)
    payload: dict[str, Any] = {
        "schema": "diar_fp_v1",
        "backend": norm_backend,
        "num_speakers": num_speakers,
        "asr_backend": str(asr_backend),
        "asr_model": str(asr_model),
        "audio_type": str(audio_type),
        "asset_digests": (
            _sherpa_asset_digests(manifest_file) if norm_backend == "sherpa_onnx" else "builtin"
        ),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def resolve_effective_diarization_decision(
    audio_path: str,
    *,
    config: ShadowDiarizationConfig | None = None,
    asr_backend: str = "faster",
    asr_model: str = "kb-whisper-large",
    explicit_backend: str | None = None,
    explicit_num_speakers: int | None = 2,
    manifest_file: Path | None = None,
) -> DiarizationRuntimeDecision:
    """Snapshot effective diarization backend & shadow decision before ASR starts."""
    cfg = resolve_shadow_config(config)
    audio_info = inspect_audio_type(audio_path)
    audio_type = cast(AudioType, audio_info["audio_type"])

    primary_fp = compute_diarization_fingerprint(
        backend=cfg.primary_backend,
        num_speakers=None if cfg.primary_backend == "heuristic" else explicit_num_speakers,
        asr_backend=asr_backend,
        asr_model=asr_model,
        audio_type=audio_type,
        manifest_file=manifest_file,
    )
    candidate_fp = compute_diarization_fingerprint(
        backend=cfg.candidate_backend,
        num_speakers=cfg.candidate_num_speakers,
        asr_backend=asr_backend,
        asr_model=asr_model,
        audio_type=audio_type,
        manifest_file=manifest_file,
    )

    if explicit_backend is not None:
        eff_backend = _normalize_diarization_backend(explicit_backend)
        if eff_backend not in LOCAL_DIARIZATION_BACKENDS:
            raise ValueError(
                f"Explicit diarization backend '{explicit_backend}' is not supported locally."
            )
        return DiarizationRuntimeDecision(
            mode=cfg.mode,
            audio_type=audio_type,
            channels=audio_info["channels"],
            sample_rate=audio_info["sample_rate"],
            duration_s=audio_info["duration_s"],
            effective_backend=eff_backend,
            effective_num_speakers=explicit_num_speakers,
            primary_backend=cfg.primary_backend,
            candidate_backend=cfg.candidate_backend,
            candidate_num_speakers=cfg.candidate_num_speakers,
            run_shadow=False,
            activated=False,
            decision_reason="explicit_override",
            primary_fingerprint=primary_fp,
            candidate_fingerprint=candidate_fp,
        )

    if cfg.mode == "active":
        if audio_type in cfg.approved_audio_types:
            return DiarizationRuntimeDecision(
                mode=cfg.mode,
                audio_type=audio_type,
                channels=audio_info["channels"],
                sample_rate=audio_info["sample_rate"],
                duration_s=audio_info["duration_s"],
                effective_backend=cfg.candidate_backend,
                effective_num_speakers=cfg.candidate_num_speakers,
                primary_backend=cfg.primary_backend,
                candidate_backend=cfg.candidate_backend,
                candidate_num_speakers=cfg.candidate_num_speakers,
                run_shadow=False,
                activated=True,
                decision_reason="active_approved_audio_type",
                primary_fingerprint=primary_fp,
                candidate_fingerprint=candidate_fp,
            )
        return DiarizationRuntimeDecision(
            mode=cfg.mode,
            audio_type=audio_type,
            channels=audio_info["channels"],
            sample_rate=audio_info["sample_rate"],
            duration_s=audio_info["duration_s"],
            effective_backend=cfg.primary_backend,
            effective_num_speakers=explicit_num_speakers,
            primary_backend=cfg.primary_backend,
            candidate_backend=cfg.candidate_backend,
            candidate_num_speakers=cfg.candidate_num_speakers,
            run_shadow=False,
            activated=False,
            decision_reason="unapproved_audio_type",
            primary_fingerprint=primary_fp,
            candidate_fingerprint=candidate_fp,
        )

    if cfg.mode == "shadow":
        observe = bool(cfg.shadow_all_audio_types or audio_type in cfg.approved_audio_types)
        return DiarizationRuntimeDecision(
            mode=cfg.mode,
            audio_type=audio_type,
            channels=audio_info["channels"],
            sample_rate=audio_info["sample_rate"],
            duration_s=audio_info["duration_s"],
            effective_backend=cfg.primary_backend,
            effective_num_speakers=explicit_num_speakers,
            primary_backend=cfg.primary_backend,
            candidate_backend=cfg.candidate_backend,
            candidate_num_speakers=cfg.candidate_num_speakers,
            run_shadow=observe,
            activated=False,
            decision_reason="shadow_observation" if observe else "shadow_skipped_unapproved_type",
            primary_fingerprint=primary_fp,
            candidate_fingerprint=candidate_fp,
        )

    return DiarizationRuntimeDecision(
        mode=cfg.mode,
        audio_type=audio_type,
        channels=audio_info["channels"],
        sample_rate=audio_info["sample_rate"],
        duration_s=audio_info["duration_s"],
        effective_backend=cfg.primary_backend,
        effective_num_speakers=explicit_num_speakers,
        primary_backend=cfg.primary_backend,
        candidate_backend=cfg.candidate_backend,
        candidate_num_speakers=cfg.candidate_num_speakers,
        run_shadow=False,
        activated=False,
        decision_reason="rollout_off",
        primary_fingerprint=primary_fp,
        candidate_fingerprint=candidate_fp,
    )


def _resolved_api_state_dir() -> Path:
    from .api.settings import get_api_settings

    env_state = (os.getenv("API_STATE_DIR") or "").strip()
    if env_state:
        return Path(env_state)
    return Path(get_api_settings().state_dir)


class ShadowDiffStore:
    """Isolated JSON persistence for privacy-safe P6 shadow comparisons."""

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
            raw_explicit = (os.getenv("SENTIMENT_DIARIZATION_SHADOW_DIR") or "").strip()

        if raw_explicit:
            target = Path(raw_explicit)
        else:
            target = base_state / "shadow_diarization"

        if target.name == "calls" or target.resolve() == calls_dir:
            raise ValueError("ShadowDiffStore must stay isolated from CallStore 'calls' directory.")

        self._root = target
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def root_dir(self) -> Path:
        return self._root

    def save(self, record: dict[str, Any]) -> Path:
        """Persist a single privacy-safe shadow diff record."""
        rec_id = str(record.get("record_id") or uuid.uuid4().hex)
        safe_id = "".join(ch for ch in rec_id if ch.isalnum() or ch in {".", "_", "-"})[:128]
        if not safe_id:
            safe_id = uuid.uuid4().hex
        payload = dict(record)
        payload["record_id"] = safe_id
        payload.setdefault("schema", "diarization_shadow_diff_v1")
        payload.setdefault("created_at", datetime.now(UTC).isoformat())

        path = self._root / f"{safe_id}.json"
        with self._lock:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """List stored shadow diffs ordered newest-first."""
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
        items.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in items[:limit]]

    def summarize(self) -> dict[str, Any]:
        """Return aggregate numeric summary over stored shadow diffs."""
        records = self.list(limit=1000)
        ok_records = [r for r in records if r.get("candidate_ok")]
        word_deltas = [
            float((r.get("delta") or {}).get("assigned_word_ratio", 0.0))
            for r in ok_records
            if isinstance((r.get("delta") or {}).get("assigned_word_ratio"), int | float)
        ]
        turn_deltas = [
            int((r.get("delta") or {}).get("word_turns", 0))
            for r in ok_records
            if isinstance((r.get("delta") or {}).get("word_turns"), int | float)
        ]
        by_type: dict[str, dict[str, int]] = {}
        for rec in records:
            at = str(rec.get("audio_type") or "unknown")
            bucket = by_type.setdefault(at, {"total": 0, "candidate_ok": 0, "candidate_failed": 0})
            bucket["total"] += 1
            if rec.get("candidate_ok"):
                bucket["candidate_ok"] += 1
            else:
                bucket["candidate_failed"] += 1

        return {
            "total_records": len(records),
            "candidate_ok_count": len(ok_records),
            "candidate_error_count": len(records) - len(ok_records),
            "qa_status_changed_count": sum(
                1 for r in ok_records if (r.get("delta") or {}).get("qa_status_changed") is True
            ),
            "mean_delta_assigned_word_ratio": round(sum(word_deltas) / len(word_deltas), 4)
            if word_deltas
            else None,
            "mean_delta_word_turns": round(sum(turn_deltas) / len(turn_deltas), 2)
            if turn_deltas
            else None,
            "by_audio_type": by_type,
        }


def _extract_side_metrics(
    *,
    diarization: dict[str, Any] | None,
    segments: list[Any],
    results: dict[str, Any],
) -> dict[str, Any]:
    """Extract numeric/structural metrics with zero transcript text or PII."""
    diar = diarization if isinstance(diarization, dict) else {}
    seg_dicts = [s.to_dict() if hasattr(s, "to_dict") else dict(s) for s in segments]
    total_segs = len(seg_dicts)
    assigned_segs = sum(
        1 for s in seg_dicts if str(s.get("speaker") or "").strip().upper() not in {"", "UNKNOWN"}
    )
    raw_role = results.get("role")
    role_res: dict[str, Any] = raw_role if isinstance(raw_role, dict) else {}
    raw_map = role_res.get("roles")
    role_map: dict[str, Any] = raw_map if isinstance(raw_map, dict) else {}
    roles_detected = sorted(
        {
            str(role)
            for role in role_map.values()
            if str(role).strip().lower() in {"agent", "customer"}
        }
    )

    raw_wt = results.get("word_turns")
    wt: dict[str, Any] = (
        raw_wt if isinstance(raw_wt, dict) else build_word_turns(seg_dicts, role_map=role_map)
    )

    raw_ap = results.get("agent_performance")
    ap: dict[str, Any] = raw_ap if isinstance(raw_ap, dict) else {}
    raw_ap_agent = ap.get("agent")
    ap_agent: dict[str, Any] = raw_ap_agent if isinstance(raw_ap_agent, dict) else {}
    raw_mv2 = ap_agent.get("metrics_v2")
    ap_metrics_v2: dict[str, Any] = raw_mv2 if isinstance(raw_mv2, dict) else {}
    raw_emp = ap_metrics_v2.get("empathy")
    emp_v2: dict[str, Any] = raw_emp if isinstance(raw_emp, dict) else {}
    raw_al = results.get("active_listening")
    al: dict[str, Any] = raw_al if isinstance(raw_al, dict) else {}

    raw_qa = results.get("qa")
    qa: dict[str, Any] = raw_qa if isinstance(raw_qa, dict) else {}
    raw_score = qa.get("overall_qa_score")
    raw_cov = qa.get("coverage")
    not_eval = qa.get("not_evaluable_criteria")
    return {
        "backend_actual": diar.get("backend"),
        "speakers_detected": int(diar.get("num_speakers") or 0),
        "segment_count": total_segs,
        "assigned_segments": assigned_segs,
        "unknown_segments": total_segs - assigned_segs,
        "assigned_word_ratio": float(wt.get("assigned_word_ratio") or 0.0),
        "unknown_word_ratio": float(wt.get("unknown_word_ratio") or 0.0),
        "overlap_words": int(wt.get("overlap_word_count") or 0),
        "word_turn_count": int(wt.get("turn_count") or 0),
        "source_segment_count_preserved": wt.get("source_segment_count") == total_segs,
        "roles_detected": roles_detected,
        "agent_status": ap_agent.get("status"),
        "agent_empathy_status": emp_v2.get("status"),
        "listening_status": al.get("status"),
        "qa_status": qa.get("status"),
        "qa_closure_status": qa.get("closure_status"),
        "qa_resolution_status": qa.get("resolution_status"),
        "qa_score": float(raw_score) if isinstance(raw_score, int | float) else None,
        "qa_coverage_ratio": float(raw_cov) if isinstance(raw_cov, int | float) else None,
        "qa_evaluable_count": int(qa.get("evaluable_criteria_count") or 0),
        "qa_not_evaluable_count": len(not_eval) if isinstance(not_eval, list) else 0,
    }


def _compute_side_deltas(
    primary: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    p_score = primary.get("qa_score")
    c_score = candidate.get("qa_score")
    return {
        "assigned_word_ratio": round(
            float(candidate.get("assigned_word_ratio") or 0.0)
            - float(primary.get("assigned_word_ratio") or 0.0),
            4,
        ),
        "word_turns": int(candidate.get("word_turn_count") or 0)
        - int(primary.get("word_turn_count") or 0),
        "qa_status_changed": primary.get("qa_status") != candidate.get("qa_status"),
        "qa_score": round(float(c_score) - float(p_score), 2)
        if isinstance(p_score, int | float) and isinstance(c_score, int | float)
        else None,
        "source_segment_count_preserved": bool(
            primary.get("source_segment_count_preserved")
            and candidate.get("source_segment_count_preserved")
            and primary.get("segment_count") == candidate.get("segment_count")
        ),
    }


def run_local_deterministic_eval(
    *,
    diared_transcript: Any,
    profile: str,
    qa_scorecard: str | None,
    device: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Run offline-only PII redaction, local analyzers, agent metrics, and rule-based QA."""
    from .agent_performance import compute_call_agent_performance
    from .compliance_qa import score_call_with_default_scorecard
    from .pipeline import CallAnalysisPipeline

    shadow_pipe = CallAnalysisPipeline(
        device=device,
        profile=profile,
        asr_provider="local",
        cloud_fallback_local=False,
        use_mistral_llm=False,
        deep_analysis=False,
        qa_scorecard=qa_scorecard,
    )
    shadow_pipe.llm_blocked = True

    redacted_segs, shadow_results, _ = shadow_pipe._run_local_analysis(
        list(getattr(diared_transcript, "segments", None) or []),
        selected_analyzers=["role", "sentiment", "compliance_risk", "active_listening"],
        transcript=diared_transcript,
    )
    role_res = shadow_results.get("role") or {}
    role_map = role_res.get("roles", role_res) if isinstance(role_res, dict) else {}
    role_map_dict = role_map if isinstance(role_map, dict) else {}

    sent_res = shadow_results.get("sentiment") or []
    agent_perf = compute_call_agent_performance(
        segments=cast(list[Any], redacted_segs),
        role_map=role_map_dict,
        sentiment_results=sent_res,
        profile_name=profile,
    )
    agent_perf_dict = agent_perf.model_dump()
    qa_res = score_call_with_default_scorecard(
        segments=cast(list[Any], redacted_segs),
        role_map=role_map_dict,
        local_signals={
            "agent_performance": agent_perf_dict,
            "agent_assessment": {
                "empathy_score": agent_perf.agent.empathy_score,
                "compliance_flags": agent_perf.agent.compliance_flags,
                "source": "local_rules_fas4.1",
            },
            "sentiment": sent_res,
        },
        profile_name=profile,
        use_llm=False,
        analyzer=None,
        scorecard_path=qa_scorecard or "standard_support_v1",
    )
    shadow_results["agent_performance"] = agent_perf_dict
    shadow_results["qa"] = qa_res
    shadow_results["word_turns"] = build_word_turns(redacted_segs, role_map=role_map_dict)
    return redacted_segs, shadow_results


def run_shadow_comparison(
    *,
    audio_path: str,
    primary_transcript: Any,
    primary_report: Any,
    decision: DiarizationRuntimeDecision,
    profile: str,
    qa_scorecard: str | None,
    device: str,
    store: ShadowDiffStore,
    call_ref: str | None = None,
) -> dict[str, Any]:
    """Run local shadow diarization candidate without affecting operator results or CallStore."""
    from .transcription.base import add_diarization

    primary_metrics = _extract_side_metrics(
        diarization=getattr(primary_report, "diarization", None),
        segments=getattr(primary_report, "segments", None) or [],
        results=getattr(primary_report, "results", None) or {},
    )
    safe_ref = call_ref or Path(audio_path).name

    t0 = time.perf_counter()
    candidate_ok = False
    candidate_error: str | None = None
    candidate_metrics: dict[str, Any] = {}

    try:
        tx_copy = copy.deepcopy(primary_transcript)
        diared = add_diarization(
            tx_copy,
            audio_path,
            True,
            decision.candidate_num_speakers,
            diarization_backend=decision.candidate_backend,
            device=device,
        )
        diar_info = diared.diarization if isinstance(diared.diarization, dict) else {}
        backend_actual = diar_info.get("backend")

        redacted_segs, shadow_results = run_local_deterministic_eval(
            diared_transcript=diared,
            profile=profile,
            qa_scorecard=qa_scorecard,
            device=device,
        )

        candidate_metrics = _extract_side_metrics(
            diarization=diar_info,
            segments=redacted_segs,
            results=shadow_results,
        )

        if backend_actual == decision.candidate_backend:
            candidate_ok = True
        else:
            candidate_ok = False
            candidate_error = str(
                diar_info.get("reason")
                or diar_info.get("error")
                or f"backend_mismatch:{backend_actual}"
            )
    except Exception as exc:
        candidate_ok = False
        candidate_error = type(exc).__name__
        logger.warning("Shadow diarization failed safely (operator call unaffected): %s", exc)

    candidate_latency_s = round(time.perf_counter() - t0, 4)
    delta = (
        _compute_side_deltas(primary_metrics, candidate_metrics)
        if candidate_metrics
        else {
            "assigned_word_ratio": None,
            "word_turns": None,
            "qa_status_changed": None,
            "qa_score": None,
            "source_segment_count_preserved": True,
        }
    )

    record = {
        "schema": "diarization_shadow_diff_v1",
        "record_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "call_ref": safe_ref,
        "audio_type": decision.audio_type,
        "channels": decision.channels,
        "sample_rate": decision.sample_rate,
        "duration_s": decision.duration_s,
        "decision_reason": decision.decision_reason,
        "primary_backend": decision.primary_backend,
        "candidate_backend": decision.candidate_backend,
        "candidate_num_speakers": decision.candidate_num_speakers,
        "primary_fingerprint": decision.primary_fingerprint,
        "candidate_fingerprint": decision.candidate_fingerprint,
        "candidate_ok": candidate_ok,
        "candidate_error": candidate_error,
        "candidate_latency_s": candidate_latency_s,
        "primary_metrics": primary_metrics,
        "candidate_metrics": candidate_metrics or None,
        "delta": delta,
    }
    store.save(record)
    return record


__all__ = [
    "AudioType",
    "DiarizationRuntimeDecision",
    "LOCAL_DIARIZATION_BACKENDS",
    "RolloutMode",
    "ShadowDiarizationConfig",
    "ShadowDiffStore",
    "compute_diarization_fingerprint",
    "inspect_audio_type",
    "resolve_effective_diarization_decision",
    "resolve_shadow_config",
    "run_local_deterministic_eval",
    "run_shadow_comparison",
]
