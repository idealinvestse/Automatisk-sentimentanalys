"""Pydantic schema for launcher and installer user configuration."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..customers import CustomerRegistry


class InstallProfile(StrEnum):
    """Pip requirement bundle installed in the environment."""

    minimal = "minimal"
    cli = "cli"
    api = "api"
    full = "full"
    dev = "dev"


class PathsConfig(BaseModel):
    """Filesystem paths (absolute or relative to data_root / app root)."""

    app_root: str = ""
    data_root: str = ""  # optional absolute root for bulky data (models, caches)
    hf_cache: str = "cache/hf"
    llm_cache: str = "cache/llm"
    outputs: str = "outputs"
    logs: str = ""
    incoming_calls: str = ""
    state_dir: str = ""


class AsrDefaults(BaseModel):
    backend: Literal["faster", "transformers", "whisperx"] = "faster"
    model: str = "kb-whisper-large"
    revision: Literal["standard", "strict", "subtitle"] = "strict"
    language: str = "sv"
    hotwords_file: str = "configs/callcenter_hotwords.txt"
    preprocess: bool = False
    preprocess_mode: Literal["off", "basic", "callcenter"] = "off"
    provider: Literal["local", "cloud"] = "local"
    cloud_fallback_local: bool = False
    cloud_provider: Literal["deepgram"] = "deepgram"

    @field_validator("preprocess_mode", mode="before")
    @classmethod
    def _coerce_preprocess_mode(cls, value: object) -> object:
        if isinstance(value, bool):
            return "basic" if value else "off"
        return value


class LlmConfig(BaseModel):
    enabled: bool = False
    provider: str = "openrouter"
    default_model: str = "mistralai/mistral-medium-3-5"
    cost_budget_per_call: float = 0.08
    anonymize_before_llm: bool = False
    log_external_calls: bool = True
    lmstudio_base_url: str = "http://127.0.0.1:1234"
    lmstudio_context_length: int = 70000
    lmstudio_reasoning: str = "off"
    lmstudio_max_concurrency: int = 1

    @field_validator("lmstudio_context_length")
    @classmethod
    def _validate_lmstudio_context(cls, value: int) -> int:
        if not 8192 <= value <= 262144:
            raise ValueError("LM Studio context length must be between 8192 and 262144")
        return value

    @field_validator("lmstudio_reasoning")
    @classmethod
    def _validate_lmstudio_reasoning(cls, value: str) -> str:
        if value != "off":
            raise ValueError("LM Studio reasoning must be off")
        return value

    @field_validator("lmstudio_max_concurrency")
    @classmethod
    def _single_lmstudio_inference(cls, value: int) -> int:
        if value != 1:
            raise ValueError("LM Studio max concurrency must be 1")
        return value


class DiarizationRolloutConfig(BaseModel):
    """Fail-closed rollout configuration for local mono/stereo diarization (P6)."""

    mode: Literal["off", "shadow", "active"] = "off"
    primary_backend: str = "heuristic"
    candidate_backend: str = "sherpa_onnx"
    candidate_num_speakers: int | None = 2
    approved_audio_types: list[Literal["mono", "stereo"]] = Field(default_factory=list)
    shadow_all_audio_types: bool = True
    store_dir: str = ""


class CoachingV2RolloutConfig(BaseModel):
    """Fail-closed rollout configuration for coaching_support_v2 (PR 10)."""

    mode: Literal["off", "shadow", "active"] = "off"
    approved_profiles: list[str] = Field(default_factory=list)
    decision_record_ref: str = ""
    store_dir: str = ""


class ServicesConfig(BaseModel):
    api_enabled: bool = True
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    dashboard_enabled: bool = True
    dashboard_port: int = 3000
    dashboard_ui: Literal["webui"] = "webui"

    @field_validator("dashboard_ui", mode="before")
    @classmethod
    def _coerce_dashboard_ui(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"nicegui", "ng", "streamlit", "next", "nextjs"}:
                return "webui"
            return normalized
        return value


class ApiRuntimeConfig(BaseModel):
    api_key: str = ""
    cors_origins: str = ""
    media_root: str = ""
    rate_limit_rpm: int = 0
    use_redis_cache: bool = False
    redis_url: str = ""
    allow_client_llm_key: bool = False


class AlertingRuntimeConfig(BaseModel):
    webhook_enabled: bool = False
    webhook_url: str = ""
    timeout_seconds: int = 10
    max_retries: int = 3
    circuit_breaker_threshold: int = 5
    retry_backoff_base: float = 1.0


class DashboardRuntimeConfig(BaseModel):
    api_base_url: str = "http://127.0.0.1:8000"
    storage_secret: str = ""
    dev_mode: bool = False


class RuntimeConfig(BaseModel):
    api: ApiRuntimeConfig = Field(default_factory=ApiRuntimeConfig)
    alerting: AlertingRuntimeConfig = Field(default_factory=AlertingRuntimeConfig)
    dashboard: DashboardRuntimeConfig = Field(default_factory=DashboardRuntimeConfig)


class UserConfig(BaseModel):
    """User-facing settings persisted outside the git tree."""

    version: int = 1
    install_profile: InstallProfile = InstallProfile.cli
    sentiment_profile: str = "callcenter"
    device: Literal["auto", "cpu", "cuda", "cuda:0", "mps"] = "auto"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    asr: AsrDefaults = Field(default_factory=AsrDefaults)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    services: ServicesConfig = Field(default_factory=ServicesConfig)
    diarization: DiarizationRolloutConfig = Field(default_factory=DiarizationRolloutConfig)
    coaching_v2: CoachingV2RolloutConfig = Field(default_factory=CoachingV2RolloutConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    customers: CustomerRegistry = Field(default_factory=CustomerRegistry)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    portable_mode: bool = False

    @field_validator("sentiment_profile")
    @classmethod
    def _normalize_profile(cls, v: str) -> str:
        return v.strip().lower() if v else "default"

    def resolved_app_root(self) -> Path:
        if self.paths.app_root:
            return Path(self.paths.app_root).resolve()
        return Path.cwd().resolve()

    def resolved_data_root(self) -> Path:
        """Base directory for relative bulky paths (models/caches/outputs)."""
        raw = (self.paths.data_root or "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
        return self.resolved_app_root()

    def resolve_data_path(self, value: str) -> Path:
        """Resolve a path: absolute as-is, else under data_root (or app_root)."""
        raw = (value or "").strip()
        if not raw:
            return self.resolved_data_root()
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path.resolve()
        return (self.resolved_data_root() / path).resolve()

    def resolved_user_data_dir(self) -> Path:
        if self.portable_mode:
            return self.resolved_app_root() / "user_data"
        import os

        override = os.environ.get("SENTIMENT_USER_DATA", "").strip()
        if override:
            return Path(override).expanduser()
        return Path.home() / "AppData" / "Roaming" / "Sentimentanalys"

    def resolved_logs_dir(self) -> Path:
        if self.paths.logs:
            return self.resolve_data_path(self.paths.logs)
        return self.resolved_user_data_dir() / "logs"

    def resolved_hf_home(self) -> Path:
        return self.resolve_data_path(self.paths.hf_cache)

    def resolved_llm_cache(self) -> Path:
        return self.resolve_data_path(self.paths.llm_cache)

    def resolved_outputs(self) -> Path:
        return self.resolve_data_path(self.paths.outputs)
