"""Tests for Phase P6: local shadow diarization, rollout/rollback, and R08 draft scaffold."""

from __future__ import annotations

import json
import threading
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from src.benchmarks.audio_runner import build_reference_call_skeletons
from src.benchmarks.diarization_eval import load_reference_calls
from src.core.models import Segment, Transcript, Word
from src.diarization_shadow import (
    ShadowDiarizationConfig,
    ShadowDiffStore,
    compute_diarization_fingerprint,
    inspect_audio_type,
    resolve_effective_diarization_decision,
    resolve_shadow_config,
)
from src.evaluate import app as eval_app
from src.install.config_schema import UserConfig
from src.pipeline import CallAnalysisPipeline
from src.transcription.base import add_diarization


def _write_wav(path: Path, *, channels: int = 1, rate: int = 8000, frames: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * frames * channels)
    return path


def _mock_sentiment_local(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_analyze(self: Any, texts: list[str], **_: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for text in texts or []:
            low = (text or "").lower()
            if any(w in low for w in ("tack", "bra", "hjälp", "perfekt")):
                out.append({"label": "positiv", "score": 0.9, "fallback": False})
            elif any(w in low for w in ("arg", "fel", "problem", "besviken")):
                out.append({"label": "negativ", "score": 0.9, "fallback": False})
            else:
                out.append({"label": "neutral", "score": 0.8, "fallback": False})
        return out

    monkeypatch.setattr("src.analysis.sentiment.SentimentPipeline.analyze", _fake_analyze)


def _sample_transcript(
    *,
    backend: str = "heuristic",
    speaker_assigned: bool = False,
    marker: str = "HEMLIG_PII_TEXT_P6",
) -> Transcript:
    sp_a = "SPEAKER_00" if speaker_assigned else "UNKNOWN"
    sp_b = "SPEAKER_01" if speaker_assigned else "UNKNOWN"
    src = "sherpa_onnx" if speaker_assigned else "vad_unassigned"
    return Transcript(
        model="kb-whisper-large",
        backend="faster",
        language="sv",
        duration=4.0,
        processing_time=0.2,
        segments=[
            Segment(
                start=0.0,
                end=2.0,
                text=f"Hej och välkommen till kundtjänst {marker}",
                speaker=sp_a,
                speaker_confidence=0.95 if speaker_assigned else 0.0,
                speaker_source=src,
                words=[
                    Word(word="Hej", start=0.0, end=0.5, prob=0.95, speaker=sp_a),
                    Word(word="kundtjänst", start=0.6, end=1.2, prob=0.95, speaker=sp_a),
                    Word(word=marker, start=1.3, end=1.9, prob=0.95, speaker=sp_a),
                ],
            ),
            Segment(
                start=2.0,
                end=4.0,
                text="Tack jag vill avsluta min faktura",
                speaker=sp_b,
                speaker_confidence=0.92 if speaker_assigned else 0.0,
                speaker_source=src,
                words=[
                    Word(word="Tack", start=2.0, end=2.4, prob=0.95, speaker=sp_b),
                    Word(word="faktura", start=2.5, end=3.8, prob=0.95, speaker=sp_b),
                ],
            ),
        ],
        diarization={
            "backend": backend,
            "num_speakers": 2 if speaker_assigned else 0,
            "speakers": ["SPEAKER_00", "SPEAKER_01"] if speaker_assigned else [],
            "segments": [],
            "speaker_assigned": speaker_assigned,
            "processing_time_s": 0.1,
        },
    )


def test_p6_defaults_fail_closed_and_reject_cloud_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SENTIMENT_DIARIZATION_MODE",
        "SENTIMENT_DIARIZATION_PRIMARY",
        "SENTIMENT_DIARIZATION_CANDIDATE",
        "SENTIMENT_DIARIZATION_CANDIDATE_SPEAKERS",
        "SENTIMENT_DIARIZATION_APPROVED_TYPES",
        "SENTIMENT_DIARIZATION_SHADOW_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = ShadowDiarizationConfig()
    assert cfg.mode == "off"
    assert cfg.primary_backend == "heuristic"
    assert cfg.candidate_backend == "sherpa_onnx"
    assert cfg.candidate_num_speakers == 2
    assert cfg.approved_audio_types == []

    user_cfg = UserConfig().diarization
    assert user_cfg.mode == "off"
    assert user_cfg.primary_backend == "heuristic"
    assert user_cfg.approved_audio_types == []

    resolved = resolve_shadow_config()
    assert resolved.mode == "off"
    assert resolved.approved_audio_types == []

    with pytest.raises(ValidationError):
        ShadowDiarizationConfig(candidate_backend="deepgram")
    with pytest.raises(ValidationError):
        ShadowDiarizationConfig(primary_backend="cloud")
    with pytest.raises(ValidationError):
        ShadowDiarizationConfig(approved_audio_types=["invalid_channel"])  # type: ignore[list-item]


def test_p6_shadow_mode_zero_side_effects_and_privacy_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sentiment_local(monkeypatch)
    state_dir = tmp_path / "state"
    calls_dir = state_dir / "calls"
    calls_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("API_STATE_DIR", str(state_dir))
    monkeypatch.delenv("SENTIMENT_DIARIZATION_SHADOW_DIR", raising=False)

    audio = _write_wav(tmp_path / "call_secret_dir" / "090932.wav", channels=1)
    marker = "HEMLIG_TRANSKRIPT_MARKOR_9876"

    def _fake_asr_transcribe(self: Any, *args: Any, **kwargs: Any) -> Transcript:
        be = kwargs.get("diarization_backend") or "heuristic"
        return _sample_transcript(
            backend=be,
            speaker_assigned=(be == "sherpa_onnx"),
            marker=marker,
        )

    def _fake_add_diarization(
        transcript: Transcript,
        audio_path: str,
        diarize: bool,
        num_speakers: int | None,
        diarization_backend: str | None = None,
        **_: Any,
    ) -> Transcript:
        be = diarization_backend or "heuristic"
        return _sample_transcript(
            backend=be,
            speaker_assigned=(be == "sherpa_onnx"),
            marker=marker,
        )

    llm_calls = 0
    cloud_calls = 0
    alert_calls = 0

    def _spy_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal llm_calls
        llm_calls += 1
        return {"fallback": True, "meta": {"llm_used": False}}

    def _spy_cloud(*args: Any, **kwargs: Any) -> Transcript:
        nonlocal cloud_calls
        cloud_calls += 1
        raise AssertionError("Cloud ASR must never be invoked by P6")

    def _spy_alerts(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal alert_calls
        alert_calls += 1
        return []

    with (
        patch("src.pipeline.AsrRouter.transcribe", _fake_asr_transcribe),
        patch("src.pipeline.AsrRouter._transcribe_cloud", _spy_cloud),
        patch("src.transcription.base.add_diarization", _fake_add_diarization),
        patch("src.pipeline_steps.run_llm_holistic", _spy_llm),
        patch("src.alerting.run_alerts_on_results", _spy_alerts),
    ):
        monkeypatch.setenv("SENTIMENT_DIARIZATION_MODE", "off")
        pipe_off = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
        report_off = pipe_off.analyze_audio(str(audio))

        baseline_llm = llm_calls
        baseline_alerts = alert_calls

        monkeypatch.setenv("SENTIMENT_DIARIZATION_MODE", "shadow")
        pipe_shadow = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
        report_shadow = pipe_shadow.analyze_audio(str(audio))

    # Operator outputs are identical and Calls store stays completely untouched.
    assert report_shadow.diarization == report_off.diarization
    assert [s["speaker"] for s in report_shadow.segments] == [
        s["speaker"] for s in report_off.segments
    ]
    assert report_shadow.results["qa"]["status"] == report_off.results["qa"]["status"]
    assert (
        report_shadow.results["word_turns"]["turn_count"]
        == report_off.results["word_turns"]["turn_count"]
    )
    assert list(calls_dir.iterdir()) == []
    assert cloud_calls == 0
    assert llm_calls == baseline_llm
    assert alert_calls == baseline_alerts * 2  # only primary calls alerts, shadow never does

    shadow_files = list((state_dir / "shadow_diarization").glob("*.json"))
    assert len(shadow_files) == 1
    raw_shadow_json = shadow_files[0].read_text(encoding="utf-8")
    assert marker not in raw_shadow_json
    assert "call_secret_dir" not in raw_shadow_json
    assert "kundtjänst" not in raw_shadow_json

    loaded = json.loads(raw_shadow_json)
    assert loaded["schema"] == "diarization_shadow_diff_v1"
    assert loaded["candidate_ok"] is True
    assert loaded["primary_fingerprint"] != loaded["candidate_fingerprint"]
    assert loaded["primary_metrics"]["backend_actual"] == "heuristic"
    assert loaded["candidate_metrics"]["backend_actual"] == "sherpa_onnx"
    assert loaded["delta"]["assigned_word_ratio"] == 1.0
    assert loaded["delta"]["source_segment_count_preserved"] is True

    with pytest.raises(ValueError, match="isolated"):
        ShadowDiffStore(store_dir=calls_dir)


def test_p6_fingerprints_separate_primary_candidate_and_manifest_changes(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"artifacts": {"segmentation": {"extracted_sha256": "aaa111"}}}),
        encoding="utf-8",
    )
    mono = _write_wav(tmp_path / "mono.wav", channels=1)

    fp_a = compute_diarization_fingerprint(
        backend="sherpa_onnx",
        num_speakers=2,
        asr_backend="faster",
        asr_model="kb-whisper-large",
        audio_type="mono",
        manifest_file=manifest,
    )
    fp_auto = compute_diarization_fingerprint(
        backend="sherpa_onnx",
        num_speakers=None,
        asr_backend="faster",
        asr_model="kb-whisper-large",
        audio_type="mono",
        manifest_file=manifest,
    )
    fp_med = compute_diarization_fingerprint(
        backend="sherpa_onnx",
        num_speakers=2,
        asr_backend="faster",
        asr_model="kb-whisper-medium",
        audio_type="mono",
        manifest_file=manifest,
    )
    fp_stereo = compute_diarization_fingerprint(
        backend="sherpa_onnx",
        num_speakers=2,
        asr_backend="faster",
        asr_model="kb-whisper-large",
        audio_type="stereo",
        manifest_file=manifest,
    )
    manifest.write_text(
        json.dumps({"artifacts": {"segmentation": {"extracted_sha256": "bbb222"}}}),
        encoding="utf-8",
    )
    fp_new_weights = compute_diarization_fingerprint(
        backend="sherpa_onnx",
        num_speakers=2,
        asr_backend="faster",
        asr_model="kb-whisper-large",
        audio_type="mono",
        manifest_file=manifest,
    )

    assert len({fp_a, fp_auto, fp_med, fp_stereo, fp_new_weights}) == 5

    decision = resolve_effective_diarization_decision(
        str(mono),
        config=ShadowDiarizationConfig(mode="shadow"),
        manifest_file=manifest,
    )
    assert decision.primary_fingerprint != decision.candidate_fingerprint


def test_p6_active_rollout_approved_audio_type_gating(tmp_path: Path) -> None:
    mono = _write_wav(tmp_path / "mono.wav", channels=1)
    stereo = _write_wav(tmp_path / "stereo.wav", channels=2)
    unknown = tmp_path / "unknown.bin"
    unknown.write_bytes(b"not-a-wav")

    assert inspect_audio_type(str(mono))["audio_type"] == "mono"
    assert inspect_audio_type(str(stereo))["audio_type"] == "stereo"
    assert inspect_audio_type(str(unknown))["audio_type"] == "unknown"

    cfg = ShadowDiarizationConfig(
        mode="active",
        primary_backend="heuristic",
        candidate_backend="sherpa_onnx",
        candidate_num_speakers=2,
        approved_audio_types=["mono"],
    )

    dec_mono = resolve_effective_diarization_decision(str(mono), config=cfg)
    assert dec_mono.activated is True
    assert dec_mono.effective_backend == "sherpa_onnx"
    assert dec_mono.effective_num_speakers == 2
    assert dec_mono.decision_reason == "active_approved_audio_type"

    dec_stereo = resolve_effective_diarization_decision(str(stereo), config=cfg)
    assert dec_stereo.activated is False
    assert dec_stereo.effective_backend == "heuristic"
    assert dec_stereo.decision_reason == "unapproved_audio_type"

    dec_unknown = resolve_effective_diarization_decision(str(unknown), config=cfg)
    assert dec_unknown.activated is False
    assert dec_unknown.effective_backend == "heuristic"
    assert dec_unknown.decision_reason == "unapproved_audio_type"


def test_p6_mid_job_rollback_does_not_break_inflight_and_blocks_next_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sentiment_local(monkeypatch)
    audio1 = _write_wav(tmp_path / "job1.wav", channels=1)
    audio2 = _write_wav(tmp_path / "job2.wav", channels=1)

    monkeypatch.setenv("SENTIMENT_DIARIZATION_MODE", "active")
    monkeypatch.setenv("SENTIMENT_DIARIZATION_APPROVED_TYPES", "mono")

    job1_in_asr = threading.Event()
    allow_job1_finish = threading.Event()
    recorded_backends: dict[str, str | None] = {}
    job1_result: dict[str, Any] = {}

    def _fake_asr_transcribe(self: Any, audio_path: str, *args: Any, **kwargs: Any) -> Transcript:
        name = Path(audio_path).name
        be = kwargs.get("diarization_backend")
        recorded_backends[name] = be
        if name == "job1.wav":
            job1_in_asr.set()
            assert allow_job1_finish.wait(timeout=15.0)
        return _sample_transcript(backend=be or "heuristic", speaker_assigned=(be == "sherpa_onnx"))

    def _run_job1() -> None:
        try:
            pipe1 = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
            pipe1.llm_blocked = True
            job1_result["report"] = pipe1.analyze_audio(str(audio1))
        except BaseException as exc:
            job1_result["error"] = exc

    with (
        patch("src.pipeline.AsrRouter.transcribe", _fake_asr_transcribe),
        patch("transformers.pipeline", side_effect=OSError("offline unit test")),
    ):
        t1 = threading.Thread(target=_run_job1)
        t1.start()
        assert job1_in_asr.wait(timeout=15.0)

        # Rollback while Job 1 is mid-flight.
        monkeypatch.setenv("SENTIMENT_DIARIZATION_MODE", "off")
        monkeypatch.delenv("SENTIMENT_DIARIZATION_APPROVED_TYPES", raising=False)

        pipe2 = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
        pipe2.llm_blocked = True
        report2 = pipe2.analyze_audio(str(audio2))

        allow_job1_finish.set()
        t1.join(timeout=15.0)
        assert not t1.is_alive()

    assert "error" not in job1_result, f"Job 1 failed: {job1_result.get('error')!r}"
    assert recorded_backends["job1.wav"] == "sherpa_onnx"
    assert recorded_backends["job2.wav"] == "heuristic"
    assert job1_result["report"].diarization["backend"] == "sherpa_onnx"
    assert report2.diarization["backend"] == "heuristic"
    assert all(seg["speaker"] == "UNKNOWN" for seg in report2.segments)


def test_p6_candidate_failure_falls_back_to_unknown_without_cloud_switch() -> None:
    tx = _sample_transcript(backend="heuristic", speaker_assigned=False)
    with patch("src.diarization.DiarizationPipeline", side_effect=RuntimeError("onnx load boom")):
        out = add_diarization(
            tx,
            "missing.wav",
            diarize=True,
            num_speakers=2,
            diarization_backend="sherpa_onnx",
        )

    assert out.diarization is not None
    assert out.diarization["backend"] == "failed"
    assert out.diarization["fallback_backend"] == "heuristic"
    assert out.diarization["fallback_from"] == "sherpa_onnx"
    assert out.diarization["speaker_assigned"] is False
    assert all(seg.speaker == "UNKNOWN" for seg in out.segments)
    assert all(w.speaker == "UNKNOWN" for seg in out.segments for w in seg.words)


def test_p6_shadow_exception_never_breaks_operator_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sentiment_local(monkeypatch)
    state_dir = tmp_path / "state"
    monkeypatch.setenv("API_STATE_DIR", str(state_dir))
    monkeypatch.setenv("SENTIMENT_DIARIZATION_MODE", "shadow")
    audio = _write_wav(tmp_path / "call.wav", channels=1)

    with (
        patch(
            "src.pipeline.AsrRouter.transcribe",
            return_value=_sample_transcript(backend="heuristic", speaker_assigned=False),
        ),
        patch(
            "src.transcription.base.add_diarization",
            side_effect=RuntimeError("shadow boom"),
        ),
    ):
        pipe = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
        report = pipe.analyze_audio(str(audio))

    assert report.diarization is not None
    assert report.diarization["backend"] == "heuristic"
    records = ShadowDiffStore(state_dir=state_dir).list()
    assert len(records) == 1
    assert records[0]["candidate_ok"] is False
    assert records[0]["candidate_error"] == "RuntimeError"


def test_p6_r08_reference_draft_guard_and_schema_validity(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "091922.wav", channels=1)

    with pytest.raises(ValueError, match="tracked repo path"):
        build_reference_call_skeletons(
            [str(audio)],
            output_path=Path("docs") / "leak_draft.yaml",
            device="cpu",
        )
    with pytest.raises(ValueError, match="tracked repo path"):
        build_reference_call_skeletons(
            [str(audio)],
            output_path=Path("samples") / "audio" / "leak_draft.yaml",
            device="cpu",
        )

    out_yaml = tmp_path / "r08_draft.yaml"
    mixed_tx = _sample_transcript(backend="sherpa_onnx", speaker_assigned=True)
    mixed_tx.segments.append(
        Segment(
            start=4.0,
            end=5.0,
            text="Oklar talarroll",
            speaker="UNKNOWN",
            speaker_confidence=0.0,
            speaker_source="vad_unassigned",
            words=[
                Word(word="Oklar", start=4.0, end=4.4, prob=0.9, speaker="UNKNOWN"),
                Word(word="talarroll", start=4.5, end=5.0, prob=0.9, speaker="UNKNOWN"),
            ],
        )
    )
    with patch("src.transcription.router.AsrRouter.transcribe", return_value=mixed_tx):
        saved = build_reference_call_skeletons(
            [str(audio)],
            output_path=out_yaml,
            device="cpu",
            split="dev",
        )

    assert saved.is_file()
    text = saved.read_text(encoding="utf-8")
    assert text.startswith("# DRAFT R08 ReferenceCall annotations")
    loaded = load_reference_calls(saved)
    assert len(loaded) == 1
    assert loaded[0].split == "dev"
    assert len(loaded[0].turns) >= 2
    assert any(turn.role == "other" and turn.ambiguous is True for turn in loaded[0].turns)


def test_p6_cli_diarize_shadow_and_init_ref_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_sentiment_local(monkeypatch)
    runner = CliRunner()
    audio = _write_wav(tmp_path / "cli_call.wav", channels=1)
    shadow_dir = tmp_path / "cli_shadow"
    shadow_out = tmp_path / "shadow_report.json"
    draft_out = tmp_path / "cli_draft.yaml"
    marker = "CLI_SECRET_WORDS_42"

    def _fake_asr(self: Any, *args: Any, **kwargs: Any) -> Transcript:
        diar = kwargs.get("diarize")
        be = kwargs.get("diarization_backend") or "heuristic"
        return _sample_transcript(
            backend=be if diar else "faster",
            speaker_assigned=bool(diar and be == "sherpa_onnx"),
            marker=marker,
        )

    def _fake_diar(
        transcript: Transcript,
        audio_path: str,
        diarize: bool,
        num_speakers: int | None,
        diarization_backend: str | None = None,
        **_: Any,
    ) -> Transcript:
        be = diarization_backend or "heuristic"
        return _sample_transcript(
            backend=be,
            speaker_assigned=(be == "sherpa_onnx"),
            marker=marker,
        )

    with (
        patch("src.transcription.router.AsrRouter.transcribe", _fake_asr),
        patch("src.transcription.base.add_diarization", _fake_diar),
    ):
        res_shadow = runner.invoke(
            eval_app,
            [
                "audio",
                "diarize-shadow",
                "--file",
                str(audio),
                "--shadow-dir",
                str(shadow_dir),
                "--output",
                str(shadow_out),
                "--device",
                "cpu",
            ],
        )
        assert res_shadow.exit_code == 0, res_shadow.output
        assert shadow_out.is_file()
        assert marker not in shadow_out.read_text(encoding="utf-8")

        res_ref = runner.invoke(
            eval_app,
            [
                "audio",
                "diarize-init-ref",
                "--file",
                str(audio),
                "--output",
                str(draft_out),
                "--device",
                "cpu",
            ],
        )
        assert res_ref.exit_code == 0, res_ref.output
        assert draft_out.is_file()
        assert len(load_reference_calls(draft_out)) == 1
