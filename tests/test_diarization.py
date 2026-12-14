"""Tests for diarization module."""

from __future__ import annotations

import pytest

from src.diarization import DiarizationPipeline, DiarizationResult, SpeakerSegment


class TestSpeakerSegment:
    def test_creation(self):
        s = SpeakerSegment(start=0.0, end=5.0, speaker="SPEAKER_0")
        assert s.start == 0.0
        assert s.end == 5.0
        assert s.speaker == "SPEAKER_0"
        assert s.confidence == 1.0


class TestDiarizationResult:
    def test_empty(self):
        r = DiarizationResult()
        assert r.num_speakers == 0
        assert r.segments == []
        assert r.speakers == []

    def test_speaker_timeline(self):
        segs = [
            SpeakerSegment(0.0, 3.0, "SPEAKER_0"),
            SpeakerSegment(3.0, 6.0, "SPEAKER_1"),
            SpeakerSegment(6.0, 8.0, "SPEAKER_0"),
        ]
        r = DiarizationResult(
            segments=segs, num_speakers=2, speakers=["SPEAKER_0", "SPEAKER_1"], audio_duration_s=8.0
        )
        timeline = r.speaker_timeline("SPEAKER_0")
        assert len(timeline) == 2
        assert timeline[0] == (0.0, 3.0)
        assert timeline[1] == (6.0, 8.0)

    def test_speaker_ratio(self):
        segs = [
            SpeakerSegment(0.0, 4.0, "SPEAKER_0"),
            SpeakerSegment(4.0, 10.0, "SPEAKER_1"),
        ]
        r = DiarizationResult(
            segments=segs,
            num_speakers=2,
            speakers=["SPEAKER_0", "SPEAKER_1"],
            audio_duration_s=10.0,
        )
        assert r.speaker_ratio("SPEAKER_0") == 0.4
        assert r.speaker_ratio("SPEAKER_1") == 0.6

    def test_to_dict(self):
        segs = [SpeakerSegment(0.0, 2.0, "SPEAKER_0")]
        r = DiarizationResult(
            segments=segs,
            num_speakers=1,
            speakers=["SPEAKER_0"],
            backend="heuristic",
            processing_time_s=0.5,
        )
        d = r.to_dict()
        assert d["num_speakers"] == 1
        assert d["backend"] == "heuristic"
        assert len(d["segments"]) == 1


class TestDiarizationPipeline:
    def test_init_heuristic(self):
        dp = DiarizationPipeline(backend="heuristic")
        assert dp.backend == "heuristic"
        assert dp._pipeline is None

    def test_hf_token_from_huggingface_hub_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "hub-token")
        dp = DiarizationPipeline(backend="heuristic")
        assert dp.hf_token == "hub-token"

    def test_explicit_hf_token_overrides_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HF_TOKEN", "env-token")
        monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "hub-token")
        dp = DiarizationPipeline(backend="heuristic", hf_token="explicit")
        assert dp.hf_token == "explicit"

    def test_assign_speakers_to_segments(self):
        dp = DiarizationPipeline()
        asr_segs = [
            {"start": 0.0, "end": 5.0, "text": "Hej"},
            {"start": 5.0, "end": 10.0, "text": "Hej själv"},
        ]
        diar_segs = [
            SpeakerSegment(0.0, 4.0, "SPEAKER_0"),
            SpeakerSegment(4.0, 10.0, "SPEAKER_1"),
        ]
        diar = DiarizationResult(
            segments=diar_segs, num_speakers=2, speakers=["SPEAKER_0", "SPEAKER_1"]
        )
        result = dp.assign_speakers_to_segments(asr_segs, diar)
        assert result[0]["speaker"] == "SPEAKER_0"
        assert result[0]["overlap"] is False
        assert result[1]["speaker"] == "SPEAKER_1"

    def test_assign_speakers_empty_diarization(self):
        dp = DiarizationPipeline()
        asr_segs = [{"start": 0.0, "end": 5.0, "text": "Hej"}]
        diar = DiarizationResult()
        result = dp.assign_speakers_to_segments(asr_segs, diar)
        assert result[0]["speaker"] == "UNKNOWN"


def test_no_activity_does_not_invent_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing VAD evidence cannot create timed turns or speaker identities."""
    dp = DiarizationPipeline()
    monkeypatch.setattr(dp, "_load_audio_numpy", lambda *_: None)
    monkeypatch.setattr(dp, "_get_audio_duration", lambda *_: 12.0)
    diar = dp._diarize_heuristic("synthetic.wav", None, 0.3)
    assert diar.segments == []
    rows = dp.assign_speakers_to_segments([{"start": i, "end": i + 1} for i in (0, 7)], diar)
    assert all(r["speaker"] == "UNKNOWN" and r["speaker_confidence"] == 0 for r in rows)


def test_overlapping_speakers_are_flagged() -> None:
    """Only concurrent speakers count as crosstalk."""
    diar = DiarizationResult(segments=[SpeakerSegment(0, 3, "A"), SpeakerSegment(2, 4, "B")])
    row = DiarizationPipeline().assign_speakers_to_segments([{"start": 0, "end": 4}], diar)[0]
    assert row["overlap"] and row["overlap_speakers"] == ["A", "B"]


def _force_sherpa_onnx_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sherpa-onnx look installed regardless of the host environment.

    CI's test job does not install the optional ``diarize-onnx`` extra, so
    without this the pipeline stops at ``sherpa_onnx_not_installed`` before
    weights/checksum handling — the behavior these tests actually cover.
    Weights resolution runs before any sherpa API use, so a stub suffices.
    """
    from types import SimpleNamespace

    monkeypatch.setattr("src.diarization._HAS_SHERPA_ONNX", True)
    monkeypatch.setattr("src.diarization.sherpa_onnx", SimpleNamespace())


class TestSherpaOnnxAndPyannoteHardening:
    def test_sherpa_onnx_missing_package_falls_back_to_unknown_with_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.diarization import clear_diarization_cache

        clear_diarization_cache()
        monkeypatch.setattr("src.diarization._HAS_SHERPA_ONNX", False)
        monkeypatch.setattr("src.diarization.sherpa_onnx", None)
        dp = DiarizationPipeline(backend="sherpa_onnx")
        assert dp.backend == "heuristic"
        assert dp.init_error == "sherpa_onnx_not_installed"

        monkeypatch.setattr(dp, "_load_audio_numpy", lambda *_: None)
        monkeypatch.setattr(dp, "_get_audio_duration", lambda *_: 4.0)
        res = dp.diarize("missing.wav", num_speakers=2)
        assert res.backend == "heuristic"
        assert res.speaker_assigned is False
        assert res.reason == "sherpa_onnx_not_installed"

    def test_sherpa_onnx_missing_weights_falls_back_to_unknown_with_reason(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.diarization import clear_diarization_cache

        clear_diarization_cache()
        _force_sherpa_onnx_importable(monkeypatch)
        dp = DiarizationPipeline(backend="sherpa_onnx", model_dir=tmp_path)
        assert dp.backend == "heuristic"
        assert dp.init_error == "missing_diarization_weights"

    def test_sherpa_onnx_checksum_mismatch_rejected(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.diarization import clear_diarization_cache
        from src.install.diarization_assets import (
            SHERPA_EMBEDDING_ARTIFACT,
            SHERPA_SEGMENTATION_ARTIFACT,
        )

        clear_diarization_cache()
        _force_sherpa_onnx_importable(monkeypatch)
        seg_file = tmp_path / SHERPA_SEGMENTATION_ARTIFACT.extracted_relpath
        seg_file.parent.mkdir(parents=True, exist_ok=True)
        seg_file.write_bytes(b"seg-bytes")
        emb_file = tmp_path / SHERPA_EMBEDDING_ARTIFACT.extracted_relpath
        emb_file.write_bytes(b"corrupt-emb-bytes")

        dp = DiarizationPipeline(backend="sherpa_onnx", model_dir=tmp_path, verify_checksums=True)
        assert dp.backend == "heuristic"
        assert dp.init_error == "checksum_mismatch"

    def test_sherpa_onnx_diarization_auto_and_fixed_speakers(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import numpy as np

        from src.diarization import clear_diarization_cache
        from src.install.diarization_assets import (
            SHERPA_EMBEDDING_ARTIFACT,
            SHERPA_SEGMENTATION_ARTIFACT,
        )

        clear_diarization_cache()
        seg_file = tmp_path / SHERPA_SEGMENTATION_ARTIFACT.extracted_relpath
        seg_file.parent.mkdir(parents=True, exist_ok=True)
        seg_file.write_bytes(b"seg-bytes")
        emb_file = tmp_path / SHERPA_EMBEDDING_ARTIFACT.extracted_relpath
        emb_file.write_bytes(b"emb-bytes")

        cluster_calls: list[dict[str, object]] = []
        created_engines: list[object] = []

        class _FakeResult:
            def __init__(self, segs):
                self._segs = segs

            def sort_by_start_time(self):
                return self._segs

        class _FakeEngine:
            def __init__(self, config) -> None:
                self.config = config
                created_engines.append(self)

            def process(self, audio_np):
                assert len(audio_np) == 32000
                return _FakeResult(
                    [
                        SimpleNamespace(start=0.0, end=1.2, speaker=0, confidence=0.88),
                        SimpleNamespace(start=1.3, end=1.55, speaker=1, confidence=0.77),
                        SimpleNamespace(start=1.6, end=1.7, speaker=0, confidence=0.9),
                    ]
                )

        def _fake_clustering(**kwargs):
            cluster_calls.append(kwargs)
            return SimpleNamespace(**kwargs)

        fake_mod = SimpleNamespace(
            OfflineSpeakerSegmentationPyannoteModelConfig=MagicMock(
                side_effect=lambda **kw: SimpleNamespace(**kw)
            ),
            OfflineSpeakerSegmentationModelConfig=MagicMock(
                side_effect=lambda **kw: SimpleNamespace(**kw)
            ),
            SpeakerEmbeddingExtractorConfig=MagicMock(
                side_effect=lambda **kw: SimpleNamespace(**kw)
            ),
            FastClusteringConfig=MagicMock(side_effect=_fake_clustering),
            OfflineSpeakerDiarizationConfig=MagicMock(
                side_effect=lambda **kw: SimpleNamespace(validate=lambda: True, **kw)
            ),
            OfflineSpeakerDiarization=_FakeEngine,
        )
        monkeypatch.setattr("src.diarization._HAS_SHERPA_ONNX", True)
        monkeypatch.setattr("src.diarization.sherpa_onnx", fake_mod)

        dp = DiarizationPipeline(backend="sherpa-onnx", model_dir=tmp_path, verify_checksums=False)
        assert dp.backend == "sherpa_onnx"
        monkeypatch.setattr(dp, "_load_audio_numpy", lambda *_: np.zeros(32000, dtype=np.float32))
        monkeypatch.setattr(dp, "_get_audio_duration", lambda *_: 2.0)

        res_auto = dp.diarize("call.wav", num_speakers=None)
        res_fixed = dp.diarize("call.wav", num_speakers=2)
        res_fixed_warm = dp.diarize("call.wav", num_speakers=2)

        assert cluster_calls[0]["num_clusters"] == -1
        assert cluster_calls[1]["num_clusters"] == 2
        assert len(created_engines) == 2
        assert res_auto.backend == "sherpa_onnx"
        assert res_fixed.num_speakers == 2
        assert res_fixed_warm.num_speakers == 2
        # Default acoustic min_segment_length=0.2 preserves 0.25s ("Ja") and skips 0.1s glitch.
        assert [(s.start, s.end, s.speaker, s.source) for s in res_auto.segments] == [
            (0.0, 1.2, "SPEAKER_00", "sherpa_onnx"),
            (1.3, 1.55, "SPEAKER_01", "sherpa_onnx"),
        ]

    def test_pyannote_device_auto_normalized_and_gated_error_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.diarization import clear_diarization_cache

        clear_diarization_cache()

        class _GatedRepoError(Exception):
            pass

        class _FakePyannote:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise _GatedRepoError("403 Client Error: gated repo")

        monkeypatch.setattr("src.diarization._HAS_PYANNOTE", True)
        monkeypatch.setattr("src.diarization.PyannotePipeline", _FakePyannote)
        monkeypatch.setattr("src.core.device.torch.cuda.is_available", lambda: False)

        dp = DiarizationPipeline(backend="pyannote", hf_token="hf_test", device="auto")
        assert dp.backend == "heuristic"
        assert dp.init_error == "gated_repo_403"

    def test_safe_tar_extract_blocks_path_traversal(self, tmp_path) -> None:
        import io
        import tarfile

        from src.install.diarization_assets import _safe_extract_tar_bz2

        archive = tmp_path / "evil.tar.bz2"
        extract_dir = tmp_path / "dest"
        extract_dir.mkdir()
        with tarfile.open(archive, "w:bz2") as tf:
            info = tarfile.TarInfo("../evil.txt")
            data = b"pwn"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        with pytest.raises(ValueError, match="traversal"):
            _safe_extract_tar_bz2(archive, extract_dir)
        assert not (tmp_path / "evil.txt").exists()

    def test_diarization_assets_manifest_and_sha256(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.install.diarization_assets import (
            compute_sha256,
            resolve_sherpa_diarization_paths,
            verify_sha256,
        )

        seg = tmp_path / "custom_seg.onnx"
        emb = tmp_path / "custom_emb.onnx"
        seg.write_bytes(b"seg-model-content")
        emb.write_bytes(b"emb-model-content")
        digest = compute_sha256(seg)
        assert verify_sha256(seg, digest) is True
        assert verify_sha256(seg, "0" * 64) is False

        monkeypatch.setenv("SHERPA_ONNX_SEG_MODEL", str(seg))
        monkeypatch.setenv("SHERPA_ONNX_EMB_MODEL", str(emb))
        paths = resolve_sherpa_diarization_paths(verify_checksums=False)
        assert paths.segmentation_model == seg
        assert paths.embedding_model == emb

    def test_load_audio_numpy_wav_fallback_resamples_8khz_to_16khz(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import subprocess
        import wave

        import numpy as np

        wav_path = tmp_path / "mono8k.wav"
        t = np.linspace(0.0, 0.25, 2000, endpoint=False)
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(pcm.tobytes())

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")),
        )
        audio = DiarizationPipeline._load_audio_numpy(str(wav_path))
        assert audio is not None
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert 3998 <= len(audio) <= 4002
        assert np.isfinite(audio).all()
